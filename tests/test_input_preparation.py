"""Readiness, ownership and numerical checks for asynchronous H3 time inputs."""

import threading
import time
import unittest

import torch

from monowire.models.h3.input_preparation import InputPreparation
from monowire.residency import RequestDataManager


class InputPreparationTests(unittest.TestCase):
    def manager(self, device="cpu"):
        manager = RequestDataManager(device, gpu_bytes=512, cpu_bytes=2048, pinned_bytes=512)
        self.addCleanup(manager.close)
        self.assertTrue(manager.reserve_request("a", 512))
        return manager

    def plan(self):
        return {"unique_timesteps": torch.tensor([0., .5, 1.]),
                "group_inverse": torch.tensor([0, 0, 1, 2])}

    def wait_ready(self, preparation, embedder, digest=None):
        deadline = time.monotonic() + 5
        while not preparation.ready(embedder, digest):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.001)

    def test_pending_upload_does_not_block_caller_or_other_ready_request(self):
        manager = self.manager()
        started, resume = threading.Event(), threading.Event()
        original = manager._copy

        def delayed(source, location):
            started.set()
            if not resume.wait(5):
                raise RuntimeError("test copy timed out")
            return original(source, location)

        manager._copy = delayed
        self.addCleanup(resume.set)
        inputs = InputPreparation(manager, "a", 0, self.plan(), 48)
        self.assertFalse(inputs.ready(lambda t: t[:, None].repeat(1, 4)))
        self.assertTrue(started.wait(1))
        from monowire.residency import DataHandle
        other = DataHandle("b", "resident")
        manager.register(other, torch.ones(2))
        lease = manager.acquire(other, version=0)
        self.assertIsNotNone(lease)
        manager.release(lease)
        self.assertFalse(inputs.ready(lambda t: t))
        resume.set()
        self.wait_ready(inputs, lambda t: t[:, None].repeat(1, 4))

    def test_exact_cpu_digest_and_repeated_eviction(self):
        manager = self.manager()
        calls = []

        def digest(value):
            self.assertEqual(value.device.type, "cpu")
            calls.append(value.clone())
            return tuple(value.flatten().tolist())

        for step in range(8):
            inputs = InputPreparation(manager, "a", step, self.plan(), 48)
            self.wait_ready(inputs, lambda t: t[:, None].repeat(1, 4), digest)
            expected = self.plan()["unique_timesteps"][:, None].repeat(1, 4)
            self.assertEqual(inputs.content_key, tuple(expected.flatten().tolist()))
            for _ in range(2):
                self.assertTrue(manager.evict(inputs.embedding_handle))
                deadline = time.monotonic() + 5
                while (acquired := manager.acquire_many(inputs.requirements)) is None:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.001)
                leases, reservation = acquired
                torch.testing.assert_close(leases[1].value, expected, rtol=0, atol=0)
                for lease in leases:
                    manager.release(lease)
                manager.discard_output(reservation)
            inputs.retire()
            self.assertEqual(manager.used, {"device": 0, "host": 0})
        self.assertEqual(len(calls), 8)

    def test_cancel_during_upload_drains_and_releases(self):
        manager = self.manager()
        inputs = InputPreparation(manager, "a", 0, self.plan(), 48)
        inputs.ready(lambda t: t[:, None].repeat(1, 4))
        manager.retire_request("a")
        deadline = time.monotonic() + 5
        while manager.records:
            manager.poll()
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.001)
        self.assertEqual(manager.used, {"device": 0, "host": 0})
        self.assertEqual(manager.pinned_used, 0)

    def test_failed_embedder_releases_reservation_and_use(self):
        manager = self.manager()
        inputs = InputPreparation(manager, "a", 0, self.plan(), 48)

        def fail(t):
            raise ValueError("embedding failed")

        with self.assertRaisesRegex(ValueError, "embedding failed"):
            self.wait_ready(inputs, fail)
        manager.retire_request("a")
        manager.poll()
        self.assertFalse(manager.writes)
        self.assertEqual(manager.used, {"device": 0, "host": 0})

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_compute_actor_returns_before_embedding_finishes(self):
        manager = self.manager("cuda:0")
        inputs = InputPreparation(manager, "a", 0, self.plan(), 48)
        # Upload before adding prior compute; the first ready() that acquires it
        # must submit embedding without waiting for that compute or its D2H hash.
        manager.register(inputs.plan_handle, inputs.plan, location="host")
        inputs.registered, inputs.plan = True, None
        deadline = time.monotonic() + 5
        while not manager.prefetch(inputs.plan_handle, version=0):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.001)
        # Initialize the repeat kernel before testing steady-state host waits;
        # CUDA lazy module loading may synchronize on its first invocation.
        warm = torch.ones(3, device="cuda:0")[:, None].repeat(1, 4)
        torch.cuda.synchronize()
        del warm
        torch.cuda._sleep(500_000_000)
        previous = torch.cuda.Event()
        previous.record()
        with torch.no_grad():
            self.assertFalse(inputs.ready(lambda t: t[:, None].repeat(1, 4), lambda t: "exact"))
            self.assertFalse(previous.query(), "Input preparation waited for previous compute")
            self.wait_ready(inputs, lambda t: t[:, None].repeat(1, 4), lambda t: "exact")
        inputs.retire()
