"""CPU regression tests for bulk condition encoding and the H3 graph worker."""

import asyncio
import json
import queue
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import aclosing, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from monowire.graph import GraphPlan
from monowire.models.h3 import condition_encoder, graph_execution, graph_worker
from monowire.models.h3.phased import PhasedH3Engine
from monowire.transport import _StageService


class ConditionTests(unittest.TestCase):
    def test_fps_is_checked_before_any_media_and_canvases_match_after_alignment(self):
        native_time = NS(minimax_h3_align_frame_count=lambda n: n + (5 - n) % 17)
        models = {
            "vllm_omni.diffusion.models.minimax_h3.time_request": native_time,
            "vllm_omni.inputs.data": NS(OmniDiffusionSamplingParams=NS),
        }
        base = dict(task_hint="ref2va", height=768, width=1344, duration_seconds=5)
        conditions = {"c1": base, "c2": dict(base, width=1360, fps=24)}
        requests = {k: dict(seed=1, condition_id=c) for k, c in zip(("a", "b"), conditions)}
        with patch.dict(sys.modules, models), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = GraphPlan(conditions, requests, {"b": "a"}, {"b": 22}, root, {})
            specs = graph_execution._request_specs(plan, root, {"c1": 1, "c2": 2})
            for spec in specs.values():
                params = condition_encoder.sampling_params(spec)
                self.assertEqual(
                    (params.width, params.height, params.num_frames, params.fps),
                    (1344, 768, 124, 24),
                )
            conditions["c2"]["width"] = 1376
            with self.assertRaisesRegex(ValueError, "Incompatible continuation"):
                graph_execution._request_specs(plan, root, {"c1": 1, "c2": 2})
            for frames in (None, 124):
                conditions["c2"].update(fps=30, frames=frames)
                engine = NS(is_ingress=True, _leader=lambda op: op())
                with self.assertRaisesRegex(ValueError, "requires 24 fps"):
                    condition_encoder.encode_conditions(
                        engine,
                        conditions,
                        asset_root=root,
                        sampling={},
                        work_dir=root,
                        on_condition=None,
                    )

    def test_all_conditions_encoded_once_across_batches(self):
        engine = object.__new__(PhasedH3Engine)
        engine.rank, engine.cpu_group = 0, None
        engine._leader = lambda fn: fn()
        loads, sizes = Counter(), []

        engine.worker, engine.trust_remote_code = NS(device="cpu"), False
        engine.model = "/unused"
        engine.encoder_device_group = engine.encoder_cpu_group = None
        engine._mark = lambda *args: None

        def load_video(*args, **kwargs):
            loads["video"] += 1
            return object()

        def load_qwen():
            self.assertNotIn("video_vae", engine._encoder_components)
            loads["qwen"] += 1
            return object()

        def run_qwen(stage, rows, lengths, *args, **kwargs):
            sizes.append(len(rows))
            return [ids for ids, _ in rows]

        def prepare(prompts, params):
            key = prompts[0]["prompt"]
            media = NS(
                images=[key],
                videos=[],
                audios=[],
                video_audios=[],
                video_edit=None,
                audio_edit=None,
                timeline_guides=[],
            )
            return [NS(media=media)], [([key], {})], [key]

        engine._prepare = prepare
        engine._media_phase = engine._encode_media
        engine._encode_text = engine._encode_text_local
        engine._load_text_stage = load_qwen
        modules = {
            "monowire.models.h3.encoder_pp": NS(run_encoder_pipeline=run_qwen),
            "vllm_omni.diffusion.models.minimax_h3.vae": NS(
                MiniMaxH3VideoVAE=load_video,
                MiniMaxH3AudioVAE=None,
            ),
            "vllm_omni.model_executor.models.minimax_h3.encoder_processing": NS(
                encode_media=lambda media, **kw: media.images[0],
            ),
        }
        engine._conditioning_payload = lambda hidden, tag, image: (hidden[0], tag, image)
        conditions = {f"c{i}": {"prompt": f"c{i}"} for i in range(326)}
        results = []
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(condition_encoder, "condition_params", return_value={}),
            patch.object(condition_encoder, "sampling_params", return_value=None),
            patch.object(condition_encoder.dist, "broadcast_object_list"),
            patch.dict(sys.modules, modules),
        ):
            args = dict(asset_root=Path(directory), sampling={}, work_dir=directory)
            condition_encoder.encode_conditions(
                engine, conditions, **args, on_condition=lambda *row: results.append(row)
            )
            self.assertEqual(results, [(k, 1, (k, k, k)) for k in conditions])
            self.assertEqual(sizes, [16] * 20 + [6])
            self.assertEqual(loads, {"video": 1, "qwen": 1})

            def fail(*args):
                raise OSError("out of space")

            with self.assertRaises(OSError):
                condition_encoder.encode_conditions(engine, conditions, **args, on_condition=fail)
            self.assertFalse(hasattr(engine, "_encoder_components"))
            self.assertEqual(list(Path(directory).iterdir()), [])


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    def test_tail_wait_reasons_span_multiple_polls(self):
        events = []
        actor = object.__new__(_StageService)
        actor.batch_trace = graph_worker.BatchTrace(events.append, 2, [0, 1, 2])
        gate = NS(capacity=False, activation=False, state=False)
        actor.tail_updates = NS(can_accept=lambda: gate.capacity, ready=lambda _: gate.state)
        actor.topology, actor.senders = NS(receive_prefetch=2), {}
        actor.rank, actor.first_rank = 2, 1
        actor.incoming, actor.tail_pending = queue.Queue(), []
        with patch.object(torch.cuda.nvtx, "range", side_effect=lambda _: nullcontext()):
            actor._next_batch()
            gate.capacity = True
            for _ in range(4):
                actor._next_batch()
            item = NS(
                message={"state_routes": [("a", 0)]},
                release=lambda: None,
                ready=NS(query=lambda: gate.activation, wait=lambda: None),
            )
            actor.incoming.put(item)
            actor._next_batch()
            gate.activation = True
            actor._next_batch()
            gate.state = True
            self.assertIs(actor._next_batch(), item.message)
        self.assertEqual(
            [e["reason"] for e in events],
            ["tail_capacity", "forward_input", "activation_transfer", "request_state"],
        )
        self.assertTrue(
            all(e["event"] == "wait_input" and e["host_end"] >= e["host_start"] for e in events)
        )
        self.assertGreater(events[1]["host_end"] - events[1]["host_start"], 0.003)

    async def test_tail_state_transfer_spans_on_both_ranks(self):
        # PP2 uses the same endpoints for activations and the independent state channel.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(torch.cuda.nvtx, "range", side_effect=lambda _: nullcontext()),
        ):
            root = Path(tmp)
            for rank, phase in ((4, "pp_send"), (5, "pp_recv")):
                pipeline = NS(source=4, destination=5, feedback=False)
                state = NS(source=4, destination=5, feedback=False)
                runtime = NS(
                    stage=NS(group=NS(ranks=[4, 5])),
                    channels={(0, 1): pipeline},
                    state_channels={(0, 1): state},
                )

                async def stream(source):
                    if rank == 4:
                        step = NS(request_id="r1", step=2)
                        with runtime.stage.batch_trace.ingress("ingress_compute", [step], [0]):
                            pass
                    with pipeline.transfer_span(phase, pipeline, {"items": [{"ticket": 0}]}):
                        pass
                    with state.transfer_span(phase, state, {"key": "r1", "step": 2, "ticket": 0}):
                        pass
                    async for item in source:
                        yield item

                with (root / f"dit-rank-{rank}.jsonl").open("w") as trace:
                    worker = graph_worker.GraphWorker(lambda _: None, trace, rank, trace_nvtx=True)
                    await worker.run(NS(config=NS(max_active_requests=1), stream=stream), runtime)

            def records(rank):
                with (root / f"dit-rank-{rank}.jsonl").open() as log:
                    return [json.loads(line) for line in log]

            ingress, *sent = records(4)
            self.assertEqual(ingress["requests"], [["r1", 2]])
            expected = [[ingress["rank"], ingress["tickets"][0]]]
            for phase, events in (("pp_send", sent), ("pp_recv", records(5))):
                self.assertEqual([row["channel"] for row in events], ["pipeline", "state"])
                for row in events:
                    self.assertEqual(
                        (row["event"], row["source"], row["destination"]), (phase, 4, 5)
                    )
                    self.assertEqual(row["owner_tickets"], expected)

    async def test_only_explicit_count_caps_claims(self):
        async def exercise(limit):
            config = NS(max_active_requests=limit)

            def output(key):
                record = {
                    "payload": {"trajectory": {"latents": {"video": [], "audio": []}}},
                    "metadata": {"minimax_h3_decode": {}},
                }
                return NS(request_id=key, error=None, output=NS(output=record))

            async def stream(source):
                async with aclosing(source):
                    first, _, _ = await anext(source)
                    second = asyncio.create_task(anext(source))
                    try:
                        await asyncio.sleep(0)
                        self.assertEqual(second.done(), limit is None)
                        yield output(first)
                        key, _, _ = await second
                        yield output(key)
                        self.assertIsNone(await anext(source, None))
                    finally:
                        second.cancel()
                        await asyncio.gather(second, return_exceptions=True)

            async def run_inline(fn, *args, **kwargs):
                return fn(*args, **kwargs)

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                torch.save({}, root / "condition")
                work = iter(
                    (k, dict(condition=root / "condition", destination=str(root / k), window=None))
                    for k in ("a", "b")
                )
                published = []

                def client(value):
                    if value is None:
                        return next(work, None)
                    self.assertTrue(Path(value.handle).is_file())
                    published.append(value.request_id)

                with (
                    (root / "trace").open("w") as trace,
                    patch.object(graph_worker, "sampling_params", return_value=None),
                    patch.object(asyncio, "to_thread", run_inline),
                ):
                    await graph_worker.GraphWorker(client, trace, 0).run(
                        NS(config=config, stream=stream), NS()
                    )
                self.assertEqual(published, ["a", "b"])

        await exercise(None)
        await exercise(1)

    def test_nsight_ticket_identity_across_replicas(self):
        rows = []
        owners = [2, 5]
        with patch.object(torch.cuda.nvtx, "range", side_effect=lambda name: nullcontext()) as mark:
            for rank, pp_ranks in ((2, [2, 4]), (5, [5, 7])):
                trace = graph_worker.BatchTrace(rows.append, rank, pp_ranks)
                with trace.ingress("ingress_compute", [NS(request_id=f"r{rank}", step=3)], [0]):
                    pass
                trace = graph_worker.BatchTrace(rows.append, pp_ranks[1], pp_ranks)
                with trace.suffix([(0, 0, 123)]):
                    pass
            forward = NS(source=2, destination=4, feedback=False)
            feedback = NS(source=4, destination=2, feedback=True)
            trace = graph_worker.BatchTrace(rows.append, 4, [2, 4])
            with trace.transfer("pp_recv", forward, {"items": [{"ticket": 0}]}):
                pass
            with trace.transfer("pp_send", feedback, {"items": [{"ticket": 0}]}):
                pass
            with trace.transfer("pp_send", forward, {"routes": [(0, 0, 123)]}):
                pass
        self.assertEqual(
            [row["owner_tickets"] for row in rows if "owner_tickets" in row], [[(2, 0)]] * 3
        )
        tickets = {
            (row["rank"], row["tickets"][0]): row["requests"][0] for row in rows if "tickets" in row
        }
        self.assertEqual(
            [tickets[tuple(row["routes"][0][:2])] for row in rows if "routes" in row],
            [(f"r{rank}", 3) for rank in owners],
        )
        self.assertEqual([c.args[0] for c in mark.call_args_list], [r["nvtx"] for r in rows])
