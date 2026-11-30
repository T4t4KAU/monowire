"""Admission transfers share residency budgets and never own the event loop."""

import asyncio
import gc
import threading
import time
import unittest
import weakref
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from monowire.async_utils import await_completion
from monowire.memory import storage_bytes
from monowire.residency import DataHandle, RequestDataManager


class InitialUploadTests(unittest.IsolatedAsyncioTestCase):
    def manager(self, device="cpu"):
        m = RequestDataManager(device, gpu_bytes=256, cpu_bytes=512, pinned_bytes=128)
        self.addCleanup(m.close)
        m.reserve_request("a", 256)
        return m

    async def test_upload_yields_and_cancel_drains_owned_storage(self):
        m = self.manager()
        h = DataHandle("a", "static")
        other = DataHandle("other", "resident")
        m.register(other, torch.ones(4))
        reservation = m.reserve_output(32, request_id="a")
        staging = m.reserve_staging(32, request_id="a")
        entered, resume = threading.Event(), threading.Event()
        upload = m._upload_initial

        def delayed(*args):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("Test transfer gate timed out")
            return upload(*args)

        m._upload_initial = delayed
        future = m.register_initial_async({h: torch.ones(8)}, reservation=reservation, staging=staging)
        task = asyncio.create_task(await_completion(asyncio.wrap_future(future)))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.assertNotIn(h, m.records)
            lease = m.acquire(other, version=0)
            self.assertIsNotNone(lease)
            m.release(lease)
            self.assertEqual(m.used["host"], 32)
            self.assertEqual(m.pinned_used, 32)
            with self.assertRaisesRegex(RuntimeError, "still owns"):
                m.release_staging(staging)
            with self.assertRaisesRegex(RuntimeError, "still owns"):
                m.discard_output(reservation)
            task.cancel()
            await asyncio.sleep(.01)
            self.assertFalse(task.done())
            resume.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            m.retire_request("a")
            self.assertNotIn(h, m.records)
            self.assertEqual(m.used, {"device": 16, "host": 0})
            self.assertEqual(m.pinned_used, 0)
        finally:
            resume.set()
            await asyncio.gather(task, return_exceptions=True)

    async def test_failed_upload_leaves_no_partial_records_or_staging(self):
        m = self.manager()
        reservation = m.reserve_output(32, request_id="a")
        staging = m.reserve_staging(32, request_id="a")

        temporary_references = []

        def fail(*args):
            partial = torch.ones(8)
            temporary_references.append(weakref.ref(partial))
            raise OSError("upload failed")

        m._upload_initial = fail
        source = torch.ones(8)
        source_reference = weakref.ref(source)
        future = m.register_initial_async({DataHandle("a", "x"): source},
                                          reservation=reservation, staging=staging)
        del source
        with self.assertRaisesRegex(OSError, "upload failed"):
            await asyncio.wrap_future(future)
        self.assertFalse(m.records)
        self.assertEqual(m.used, {"device": 32, "host": 0})
        self.assertEqual(m.pinned_used, 0)
        m.discard_output(reservation)
        m.retire_request("a")
        self.assertFalse(m.backing)
        gc.collect()
        self.assertIsNone(source_reference(), "Retained Future owns failed input after cleanup")
        self.assertTrue(all(ref() is None for ref in temporary_references))

    async def test_staging_backpressure_and_retirement(self):
        m = self.manager()
        staging = m.reserve_staging(128, request_id="a")
        self.assertIsNone(m.reserve_staging(1, request_id="a"))
        m.retire_request("a")
        self.assertIn("a", m.backing)
        m.release_staging(staging)
        m.poll()
        self.assertFalse(m.backing)
        self.assertEqual(m.used, {"device": 0, "host": 0})

    async def test_queued_upload_keeps_ownership_until_worker_runs(self):
        m = self.manager()
        existing = DataHandle("a", "existing")
        m.register(existing, torch.ones(8))
        gate = threading.Event()
        blocker = m.worker.submit(gate.wait, 5)
        out = m.reserve_output(32, request_id="a")
        staging = m.reserve_staging(32, request_id="a")
        future = m.register_initial_async({DataHandle("a", "new"): torch.ones(8)},
                                          reservation=out, staging=staging)
        try:
            self.assertFalse(future.cancel(), "Queued cancellation would bypass upload cleanup")
            with self.assertRaisesRegex(ValueError, "Invalid output reservation"):
                m.publish(existing, torch.zeros(8), previous_version=0, version=1, reservation=out)
            self.assertTrue(staging.inflight and out.inflight)
            gate.set()
            await asyncio.wait_for(asyncio.wrap_future(future), 1)
            self.assertIn(DataHandle("a", "new"), m.records)
            self.assertEqual(m.pinned_used, 0)
        finally:
            gate.set()
            await asyncio.wrap_future(blocker)

    async def test_shutdown_waits_for_initial_upload_before_releasing_reservations(self):
        m = self.manager()
        out = m.reserve_output(32, request_id="a")
        staging = m.reserve_staging(32, request_id="a")
        entered, resume = threading.Event(), threading.Event()
        upload = m._upload_initial

        def delayed(*args):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("Test gate timed out")
            return upload(*args)

        m._upload_initial = delayed
        future = m.register_initial_async({DataHandle("a", "x"): torch.ones(8)},
                                          reservation=out, staging=staging)
        closing = None
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            closing = asyncio.create_task(asyncio.to_thread(m.close))
            await asyncio.sleep(.01)
            self.assertFalse(closing.done())
            self.assertEqual(m.used["device"], 32)
            self.assertEqual(m.pinned_used, 32)
            resume.set()
            with self.assertRaises(RuntimeError):
                await asyncio.wrap_future(future)
            await closing
            self.assertEqual(m.used, {"device": 0, "host": 0})
            self.assertFalse(m.writes or m.staging or m.backing)
        finally:
            resume.set()
            if closing is not None:
                await closing

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_partial_cuda_upload_releases_storages_after_transfer_drain(self):
        for failing_op in ("pin_memory", "to"):
            with self.subTest(failing_op=failing_op):
                m = self.manager("cuda:0")
                out = m.reserve_output(48, request_id="a")
                staging = m.reserve_staging(48, request_id="a")
                h = DataHandle("a", "latents")
                video, audio = torch.ones(8), torch.ones(4)
                values = {h: {"video": [video, video[::2]], "audio": (audio,)}}
                sources = [StorageWeakRef(t.untyped_storage()) for t in (video, audio)]
                del video, audio
                copies = {"pin_memory": [], "to": []}
                live_before_drain = []

                def instrument(name):
                    original = getattr(torch.Tensor, name)

                    def copy(raw, *args, **kwargs):
                        if name == failing_op and copies[name]:
                            raise OSError(f"second {name} failed")
                        result = original(raw, *args, **kwargs)
                        copies[name].append(StorageWeakRef(result.untyped_storage()))
                        return result

                    return copy

                synchronize = m.stream.synchronize

                def drain():
                    live_before_drain.append(all(not ref.expired() for ref in copies[failing_op]))
                    synchronize()

                with (
                    patch.object(torch.Tensor, "pin_memory", instrument("pin_memory")),
                    patch.object(torch.Tensor, "to", instrument("to")),
                    patch.object(m.stream, "synchronize", drain),
                ):
                    future = m.register_initial_async(values, reservation=out, staging=staging)
                    del values
                    error = await asyncio.to_thread(future.exception, 10)
                self.assertEqual(str(error), f"second {failing_op} failed")
                self.assertIsNotNone(error.__traceback__)
                self.assertEqual(len(copies[failing_op]), 1)
                self.assertEqual(live_before_drain, [True])
                self.assertFalse(m.records)
                self.assertEqual(m.pinned_used, 0)
                m.discard_output(out)
                m.retire_request("a")
                m.close()
                self.assertEqual(m.used, {"device": 0, "host": 0})
                gc.collect()
                for ref in [*sources, *copies["pin_memory"], *copies["to"]]:
                    self.assertTrue(ref.expired(), "Upload failure retained an underlying storage")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_cuda_upload_does_not_capture_unrelated_compute(self):
        m = self.manager("cuda:0")
        # Warm allocator and upload before the causality test.
        for key in ("warm", "actual"):
            h = DataHandle("a", key)
            device = torch.ones(8, device="cuda:0")
            host = torch.arange(8, dtype=torch.int32)
            torch.cuda.synchronize()
            reservation = m.reserve_output(64, request_id="a")
            staging = m.reserve_staging(32, request_id="a")
            if key == "actual":
                torch.cuda._sleep(500_000_000)
                previous = torch.cuda.Event()
                previous.record()
            future = m.register_initial_async({h: dict(device=device, host=host)},
                                              reservation=reservation, staging=staging)
            if key == "actual":
                self.assertFalse(previous.query(), "Admission blocked its caller")
            await asyncio.wrap_future(future)
            if key == "actual":
                self.assertFalse(previous.query(), "Upload inherited unrelated compute")
            value = m.records[h].copies["device"].value
            self.assertEqual(value["device"].data_ptr(), device.data_ptr())
            torch.testing.assert_close(value["host"].cpu(), host)
            m.retire(h)


class AliasMigrationTests(unittest.TestCase):
    def test_views_share_one_storage_after_repeated_migrations(self):
        self.check_migrations("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda_views_share_one_storage_after_repeated_migrations(self):
        self.check_migrations("cuda:0")

    def check_migrations(self, device):
        m = RequestDataManager(device, gpu_bytes=64, cpu_bytes=64, pinned_bytes=64)
        base = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
        payload = dict(full=base, repeat=base, sliced=base[1:, ::2], transpose=base.T,
                       bytes=base.view(torch.uint8))
        h = DataHandle("alias", "data")
        try:
            if base.is_cuda:
                torch.cuda.synchronize()
            m.register(h, payload)
            for target in ("host", "device", "host", "device"):
                deadline = time.monotonic() + 10
                while not m.prefetch(h, version=0, location=target):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.001)
                replica = m.records[h].copies[target]
                self.assertEqual(storage_bytes(replica.value), 64)
                self.assertEqual(replica.size, 64)
                self.assertEqual(len({t.untyped_storage()._cdata for t in replica.value.values()}), 1)
                for key in payload:
                    torch.testing.assert_close(replica.value[key].cpu(), payload[key].cpu(), rtol=0, atol=0)
                    self.assertEqual(replica.value[key].stride(), payload[key].stride())
                m.evict(h, location="device" if target == "host" else "host")
            self.assertLessEqual(m.peak["device"], 64)
            self.assertLessEqual(m.peak["host"], 64)
        finally:
            m.close()
