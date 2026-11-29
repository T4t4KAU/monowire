"""Benchmark ownership, recurrent equivalence and workload admission regressions."""

import asyncio
import sys
import unittest
import weakref
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark/execution_dynamics"))
from request_adapter import RequestAdapter
from workload_policy import WorkloadPolicy

from monowire.continuous import ContinuousConfig, ContinuousScheduler
from monowire.models.h3.adapter import H3StageAdapter


class LazyRequests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.templates = {
            8: dict(
                hidden=torch.ones(8, 4),
                arguments=dict(rope_table=torch.zeros(8, 2), packed_total=8),
            )
        }
        self.model = SimpleNamespace(pp_group=None, end_layer=0)
        self.adapter = RequestAdapter(self.templates, self.model)

    async def test_admission_does_not_clone_hidden(self):
        states = await asyncio.gather(
            *(self.adapter.admit(str(i), (dict(length=8, index=i), 8)) for i in range(32))
        )
        prepared = [self.adapter.prepare(s) for s in states]
        self.assertTrue(all(s["hidden"] is None for s in states))
        self.assertTrue(all("hidden" not in p.payload for p in prepared))
        self.adapter.prepare_batch(prepared[:1])
        self.assertEqual(prepared[0].payload["hidden"].shape, (8, 4))
        self.assertTrue(all(s.get("hidden") is None for s in states))
        self.assertTrue(all("hidden" not in p.payload for p in prepared[1:]))

    async def test_export_owns_hidden_until_send_finishes(self):
        state = await self.adapter.admit("x", (dict(length=8, index=0), 2))
        prepared = self.adapter.prepare_batch([self.adapter.prepare(state)])[0]
        ref = weakref.ref(prepared.payload["hidden"])
        exported = H3StageAdapter(self.model).export_requests([prepared])
        self.assertNotIn("hidden", prepared.payload)
        self.assertIsNone(state.get("hidden"))
        self.assertIsNotNone(ref())  # Transport still owns the buffer.
        del exported
        self.assertIsNone(ref())  # No scheduler/request reference keeps it alive.

    async def test_eight_rounds_match_eager_reference(self):
        state = await self.adapter.admit("x", (dict(length=8, index=3), 8))
        expected = self.templates[8]["hidden"].clone().add_(0.003)
        for _ in range(8):
            prepared = self.adapter.prepare_batch([self.adapter.prepare(state)])[0]
            exported = H3StageAdapter(self.model).export_requests([prepared])
            output = exported[0]["hidden"] * 1.01 + 0.1
            expected = expected * 1.01 + 0.1
            self.adapter.commit(state, prepared, output)
        self.assertTrue(self.adapter.finished(state))
        torch.testing.assert_close(state["hidden"], expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(self.templates[8]["hidden"], torch.ones(8, 4)))

    async def test_workload_prefix_capacity_counts_actual_batches(self):
        adapter = RequestAdapter(
            {16384: dict(hidden=torch.zeros(1), arguments=dict(packed_total=16384))},
            None,
            WorkloadPolicy(200),
        )
        scheduler = ContinuousScheduler(
            adapter,
            SimpleNamespace(can_submit=False),
            ContinuousConfig(microbatch_size=32, downstream_batch_size=32, prefix_buffer_batches=2),
        )
        for i in range(32):
            state = await adapter.admit(str(i), (dict(length=16384, index=i), 8))
            request = SimpleNamespace(
                key=str(i), state=state, future=asyncio.get_running_loop().create_future()
            )
            scheduler._prepare(request)
        for _ in range(32):
            scheduler._prepare_batch()
        self.assertEqual(sum(map(len, scheduler.ready.values())), 2)
        self.assertEqual(sum(map(len, scheduler.ingress.values())), 30)
        self.assertFalse(scheduler._can_prepare())
        bucket = next(iter(scheduler.ready.values()))
        scheduler._take_batch(bucket)
        self.assertTrue(scheduler._can_prepare())
        scheduler._prepare_batch()
        self.assertEqual(sum(map(len, scheduler.ready.values())), 2)

    async def test_partial_batch_keeps_prefix_credit(self):
        scheduler = ContinuousScheduler(
            self.adapter, None, ContinuousConfig(microbatch_size=4, prefix_buffer_batches=1)
        )
        for i in range(4):
            state = await self.adapter.admit(str(i), (dict(length=8, index=i), 2))
            scheduler._prepare(
                SimpleNamespace(
                    key=str(i), state=state, future=asyncio.get_running_loop().create_future()
                )
            )
        scheduler._prepare_batch()
        bucket = next(iter(scheduler.ready.values()))
        self.assertEqual(len(bucket), 4)
        bucket.popleft()
        self.assertFalse(scheduler._can_prepare())
        bucket.clear()
        self.assertTrue(scheduler._can_prepare())

    async def test_cancel_metadata_only_request(self):
        state = await self.adapter.admit("x", (dict(length=8, index=0), 8))
        self.adapter.release(state)
        self.assertEqual(state, {})

    async def test_scheduler_respects_workload_and_allows_oversized_singleton(self):
        self.adapter.policy = WorkloadPolicy(target_ms=50)
        scheduler = ContinuousScheduler(self.adapter, None, ContinuousConfig(microbatch_size=32))
        bucket = deque()
        for i, length in enumerate([1024, 1024, 32768]):
            future = asyncio.get_running_loop().create_future()
            request = SimpleNamespace(key=str(i), future=future)
            prepared = SimpleNamespace(payload={"arguments": {"packed_total": length}})
            bucket.append((request, prepared))
        self.assertEqual(len(scheduler._take_batch(bucket)), 1)
        self.assertEqual(len(scheduler._take_batch(bucket)), 1)
        self.assertEqual(len(scheduler._take_batch(bucket)), 1)
        self.assertFalse(bucket)


if __name__ == "__main__":
    unittest.main()


class ExperimentConfiguration(unittest.TestCase):
    def test_residency_workload_overrides_and_validation(self):
        from run import cases_for

        overrides = dict(
            requests=96,
            lengths=[1024, 32768],
            mode="alternating",
            steps=6,
            active=16,
            bs=4,
            target_ms=200,
        )
        configured = cases_for("residency", residency=overrides)[0]
        self.assertTrue(all(configured[k] == v for k, v in overrides.items()))
        self.assertTrue(configured["diagnostic"] and configured["residency_probe"])
        self.assertEqual(cases_for("residency")[0]["lengths"], [16384])
        for invalid in (
            dict(requests=0),
            dict(lengths=[0]),
            dict(mode="alternating", lengths=[1, 1]),
            dict(lengths=[1024, 32768]),
            dict(mode="alternating", lengths=[1024, 32768], requests=65),
            dict(bs=33, target_ms=200),
            dict(bs=2),
            dict(target_ms=float("nan")),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cases_for("residency", residency=invalid)
        with self.assertRaisesRegex(ValueError, "require --suite residency"):
            cases_for("campaign", residency=overrides)

    def test_cancelled_comparisons_are_not_in_default_suites(self):
        from run import cases_for

        for suite, count in (("smoke", 2), ("gpucheck", 3), ("campaign", 26)):
            cases = cases_for(suite)
            self.assertEqual(len(cases), count)
            self.assertTrue(all(c["target_ms"] > 0 for c in cases))
            self.assertTrue(all(not c.get("residency_probe") for c in cases))
            self.assertTrue(all(c["lengths"] == [1024, 4096, 16384] for c in cases))
        self.assertTrue(cases_for("residency")[0]["residency_probe"])
        with self.assertRaises(ValueError):
            cases_for("pair32")

    def test_residency_counts_shared_condition_storage_once(self):
        import json
        import tempfile
        from unittest.mock import patch

        from residency_probe import ResidencyProbe

        condition = torch.ones(8, 4)
        hidden = torch.zeros(16, 4)
        alias = condition[:4]
        sparse = condition.to_sparse()
        with tempfile.TemporaryDirectory() as folder:
            probe = object.__new__(ResidencyProbe)
            probe.path = Path(folder) / "sample.jsonl"
            probe.rank = 0
            probe.device = 0
            probe.fixed = {}
            probe.templates = {
                "condition": condition,
                "alias": alias,
                "shared": condition,
                "hidden": hidden,
            }
            with (
                patch("residency_probe.sys._current_frames", return_value={}),
                patch(
                    "residency_probe.gc.get_objects",
                    return_value=[condition, alias, hidden, sparse],
                ),
                patch("torch.cuda.memory_allocated", return_value=0),
                patch("torch.cuda.memory_reserved", return_value=0),
                patch("torch.cuda.max_memory_allocated", return_value=0),
                patch("torch.cuda.memory_snapshot", return_value=[]),
            ):
                probe._sample("test")
            row = json.loads(probe.path.read_text())
            self.assertEqual(len(row["cpu_storages"]), 2)
            self.assertEqual(row["visible_cpu_storage_bytes"], 384)
            self.assertEqual(row["visible_storage_bytes"], 0)
            self.assertEqual(len(row["unreadable_tensors"]), 1)
            owners = row["cpu_storages"][str(condition.untyped_storage().data_ptr())]["owners"]
            self.assertIn("templates_shared_arguments.condition", owners)
            self.assertIn("templates_shared_arguments.alias", owners)
            self.assertIn("templates_shared_arguments.shared", owners)
