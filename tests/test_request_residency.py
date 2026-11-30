import gc
import threading
import time
import unittest
import weakref
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from monowire.residency import DataHandle, RequestDataManager


class Event:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        self.manager = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=128, pinned_bytes=64)

    def tearDown(self):
        self.manager.close()

    def until(self, action):
        deadline = time.monotonic() + 3
        while not action():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)

    def test_evict_prefetch_and_versioned_publication(self):
        m, h = self.manager, DataHandle("r", "latents")
        m.register(h, torch.arange(8, dtype=torch.float32))
        self.until(lambda: m.evict(h))
        self.assertEqual(m.used, {"device": 0, "host": 32})
        self.until(lambda: m.prefetch(h, version=0))
        lease = m.acquire(h, version=0)
        torch.testing.assert_close(lease.value, torch.arange(8, dtype=torch.float32))
        self.assertFalse(m.evict(h))
        event = Event()
        m.release(lease, event=event)
        self.assertFalse(m.evict(h))
        reservation = m.reserve_output(32)
        m.publish(h, torch.ones(8), previous_version=0, version=1, reservation=reservation)
        self.assertEqual(m.used["device"], 64)
        with self.assertRaises(ValueError):
            m.acquire(h, version=0)
        with self.assertRaises(ValueError):
            m.publish(h, torch.ones(8), previous_version=0, version=1)
        event.done = True
        m.poll()
        self.assertEqual(m.used, {"device": 32, "host": 0})
        m.retire_request("r")
        self.assertEqual(m.used, {"device": 0, "host": 0})

    def test_retire_waits_for_live_readers_and_migration(self):
        m, h = self.manager, DataHandle("r", "state")
        m.register(h, torch.ones(8))
        lease = m.acquire(h, version=0)
        self.assertFalse(m.prefetch(h, version=0, location="host"))
        m.retire_request("r")
        self.assertIn(h, m.records)
        m.release(lease)
        self.until(lambda: (m.poll(), not m.records)[1])
        self.assertEqual(m.pinned_used, 0)

    def test_small_budget_cycles_without_growth(self):
        m = self.manager
        handles = [DataHandle(str(i), "state") for i in range(3)]
        for h in handles:
            m.register(h, torch.ones(8))
        for _ in range(4):
            for h in handles:
                self.until(lambda: m.evict(h))
                self.until(lambda: m.prefetch(h, version=0))
                m.evict(h, location="host")
        stats = m.snapshot()
        self.assertLessEqual(stats["peak"]["device"], 128)
        self.assertLessEqual(stats["peak"]["host"], 128)
        self.assertLessEqual(stats["pinned_peak"], 64)

    def test_reject_oversized_and_duplicate(self):
        h = DataHandle("r", "state")
        with self.assertRaises(ValueError):
            self.manager.register(h, torch.ones(100))
        self.manager.register(h, torch.ones(2))
        with self.assertRaises(ValueError):
            self.manager.register(h, torch.ones(2))

    def test_failed_transfer_returns_reserved_capacity(self):
        h = DataHandle("r", "state")
        self.manager.register(h, torch.ones(8))

        def fail(*_):
            raise RuntimeError("copy failure")

        self.manager._copy = fail
        self.manager.prefetch(h, version=0, location="host")
        time.sleep(0.01)
        with self.assertRaisesRegex(RuntimeError, "copy failure"):
            self.manager.poll()
        self.assertEqual(self.manager.used["host"], 0)
        self.assertEqual(self.manager.pinned_used, 0)

    def test_failed_copy_traceback_does_not_own_partial_storage(self):
        m, h = self.manager, DataHandle("r", "state")
        m.register(h, torch.ones(8))
        references = []

        def fail(*args):
            temporary = torch.ones(8)
            references.append(weakref.ref(temporary))
            raise OSError("partial migration failed")

        m._copy = fail
        m.prefetch(h, version=0, location="host")
        future = m.records[h].pending["host"][0]
        self.until(future.done)
        error = future.exception()  # The failure report may legitimately be kept.
        try:
            m.poll()
        except OSError as raised:
            self.assertIs(raised, error)
        else:
            self.fail("Failed migration did not propagate")
        gc.collect()
        self.assertTrue(all(ref() is None for ref in references))
        self.assertEqual(str(error), "partial migration failed")
        self.assertEqual(m.used["host"], 0)

    def test_partial_multistorage_prefetch_releases_storage_with_error_retained(self):
        m, h = self.manager, DataHandle("r", "latents")
        video, audio = torch.ones(8), torch.ones(4)
        sources = [StorageWeakRef(t.untyped_storage()) for t in (video, audio)]
        m.register(h, {"video": [video, video[::2]], "audio": (audio,)})
        del video, audio
        clone = torch.Tensor.clone
        copies = []

        def fail_on_second_storage(raw):
            if copies:
                raise OSError("second storage copy failed")
            result = clone(raw)
            copies.append(StorageWeakRef(result.untyped_storage()))
            return result

        with patch.object(torch.Tensor, "clone", fail_on_second_storage):
            m.prefetch(h, version=0, location="host")
            future = m.records[h].pending["host"][0]
            error = future.exception(timeout=5)
        try:
            m.close()
        except ExceptionGroup as caught:
            shutdown_error = caught
        else:
            self.fail("Shutdown should report the failed copy")
        self.assertEqual(str(error), "second storage copy failed")
        self.assertIs(shutdown_error.exceptions[0], error)
        self.assertEqual(m.used, {"device": 0, "host": 0})
        self.assertEqual(m.pinned_used, 0)
        self.assertFalse(m.records)
        gc.collect()
        self.assertEqual(len(copies), 1)
        self.assertTrue(copies[0].expired(), "Retained traceback owns the partial copy")
        self.assertTrue(all(ref.expired() for ref in sources), "Retained traceback owns inputs")

    def test_copy_submission_failure_rolls_back_all_credits(self):
        m, h = self.manager, DataHandle("r", "state")
        m.register(h, torch.ones(8))
        with patch.object(m.worker, "submit", side_effect=RuntimeError("executor unavailable")):
            with self.assertRaisesRegex(RuntimeError, "executor unavailable"):
                m.prefetch(h, version=0, location="host")
        self.assertEqual(m.used, {"device": 32, "host": 0})
        self.assertEqual(m.pinned_used, 0)
        self.assertEqual(m.records[h].copies["device"].readers, 0)
        self.assertFalse(m.records[h].pending)
        m.retire_request("r")
        self.assertFalse(m.records)

    def test_mixed_transfer_failure_does_not_retain_successful_copies(self):
        m = self.manager
        handles = [DataHandle(key, "state") for key in ("first", "failed", "last")]
        for handle in handles:
            m.register(handle, torch.ones(4))
        failed_source = m.records[handles[1]].copies["device"]
        gate, references = threading.Event(), []
        original = m._copy

        def copy(source, location):
            if not gate.wait(3):
                raise TimeoutError("Migration test gate timed out")
            if source is failed_source:
                raise OSError("middle migration failed")
            value = original(source, location)
            references.append(weakref.ref(value))
            return value

        m._copy = copy
        try:
            for handle in handles:
                m.prefetch(handle, version=0, location="host")
            failure = m.records[handles[1]].pending["host"][0]
            gate.set()
            m.worker.shutdown(wait=True)
            # Keep both the failure Future and the full shutdown traceback.
            try:
                m.close()
            except ExceptionGroup as error:
                retained_error = error
            else:
                self.fail("Failed migration did not propagate from close")
            self.assertEqual(len(retained_error.exceptions), 1)
            self.assertIs(retained_error.exceptions[0], failure.exception())
            self.assertEqual(str(failure.exception()), "middle migration failed")
            self.assertEqual(m.used, {"device": 0, "host": 0})
            self.assertEqual(m.pinned_used, 0)
            self.assertFalse(m.records)
            gc.collect()
            self.assertEqual(len(references), 2)
            self.assertTrue(all(ref() is None for ref in references),
                            "Mixed migration failure retains a successful copy")
        finally:
            gate.set()

    def test_new_version_does_not_wait_for_old_copy(self):
        h = DataHandle("r", "state")
        m = self.manager
        m.register(h, torch.ones(8))
        gate = threading.Event()
        original = m._copy

        def delayed(*args):
            gate.wait(2)
            return original(*args)

        m._copy = delayed
        m.prefetch(h, version=0, location="host")
        reservation = m.reserve_output(32)
        m.publish(h, torch.zeros(8), previous_version=0, version=1, reservation=reservation)
        lease = m.acquire(h, version=1)
        torch.testing.assert_close(lease.value, torch.zeros(8))
        m.release(lease)
        self.assertEqual(m.used["device"], 64)
        gate.set()
        self.until(lambda: (m.poll(), not m.old_records)[1])
        self.assertEqual(m.used, {"device": 32, "host": 0})

    def test_dependency_admission_is_atomic(self):
        m = self.manager
        h = DataHandle("existing", "state")
        m.register(h, torch.ones(24))
        lease = m.acquire(h, version=0)
        with self.assertRaises(BufferError):
            m.register_many(
                {DataHandle("new", "a"): torch.ones(4), DataHandle("new", "b"): torch.ones(8)}
            )
        self.assertEqual(list(m.records), [h])
        self.assertEqual(m.used["device"], 96)
        m.release(lease)

    def test_delayed_prefetch_keeps_progress_credit_but_allows_ready_request(self):
        m = self.manager
        a, b = DataHandle("a", "state"), DataHandle("b", "state")
        delayed = Event()
        m.register(a, torch.ones(8), ready=delayed)
        m.register(b, torch.ones(8))
        self.assertIsNone(m.acquire_many({a: 0}, output_bytes=32))
        # 64 physical bytes are free, but 32 belong to A's future output.
        self.assertIsNone(m.reserve_output(64))
        self.assertIn(a, m.prefetch_claim[0])
        acquired = m.acquire_many({b: 0}, output_bytes=16)
        self.assertIsNotNone(acquired)
        leases, output = acquired
        m.release(leases[0])
        m.discard_output(output)
        delayed.done = True
        acquired = m.acquire_many({a: 0}, output_bytes=32)
        self.assertIsNotNone(acquired)
        leases, output = acquired
        m.release(leases[0])
        m.discard_output(output)
        self.assertIsNone(m.prefetch_claim)

    def test_retiring_request_returns_prefetch_progress_credit(self):
        m = self.manager
        h = DataHandle("canceled", "state")
        event = Event()
        m.register(h, torch.ones(8), ready=event)
        self.assertIsNone(m.acquire_many({h: 0}, output_bytes=32))
        m.retire_request(h.request_id)
        self.assertIsNone(m.prefetch_claim)
        event.done = True
        m.poll()
        self.assertEqual(m.used["device"], 0)

    def test_backing_admission_protects_progress_until_retirement_finishes(self):
        m = RequestDataManager("cpu", gpu_bytes=192, cpu_bytes=192, pinned_bytes=96)
        try:
            # One request needs 144 bytes plus its 48-byte update output. A
            # second must wait even if its initial data could be placed on GPU.
            self.assertTrue(m.reserve_request("a", 192))
            self.assertFalse(m.reserve_request("b", 192))
            h = DataHandle("a", "latents")
            r = m.reserve_output(144, request_id="a")
            m.register_many({h: torch.ones(12), DataHandle("a", "static"): torch.ones(24)},
                            reservation=r)
            self.until(lambda: m.evict(DataHandle("a", "static")))
            acquired = None

            def acquire():
                nonlocal acquired
                acquired = m.acquire_many({h: 0, DataHandle("a", "static"): 0}, output_bytes=48)
                return acquired is not None

            self.until(acquire)
            leases, output = acquired
            for lease in leases:
                m.release(lease)
            event = Event()
            m.publish(h, torch.zeros(12), previous_version=0, version=1,
                      reservation=output, ready=event)
            m.retire_request("a")
            self.assertFalse(m.reserve_request("b", 192))
            event.done = True
            self.assertTrue(m.reserve_request("b", 192))
            self.assertEqual(m.snapshot()["backing_reserved_bytes"], 192)
        finally:
            m.close()
        self.assertEqual(m.backing, {})

    def test_backed_requests_cycle_with_full_device_and_bounded_host(self):
        m = RequestDataManager("cpu", gpu_bytes=192, cpu_bytes=384, pinned_bytes=96)
        try:
            for key in ("a", "b"):
                self.assertTrue(m.reserve_request(key, 192))
                reservation = None

                def reserve():
                    nonlocal reservation
                    reservation = m.reserve_output(144, request_id=key)
                    return reservation is not None

                self.until(reserve)
                m.register_many({DataHandle(key, "latents"): torch.ones(12),
                                 DataHandle(key, "static"): torch.ones(24)}, reservation=reservation)
            for step in range(4):
                for key in ("a", "b"):
                    acquired = None

                    def acquire():
                        nonlocal acquired
                        acquired = m.acquire_many({DataHandle(key, "latents"): step,
                                                   DataHandle(key, "static"): 0}, output_bytes=48)
                        return acquired is not None

                    self.until(acquire)
                    leases, output = acquired
                    for lease in leases:
                        m.release(lease)
                    m.publish(DataHandle(key, "latents"), torch.full((12,), float(step)),
                              previous_version=step, version=step + 1, reservation=output)
            self.assertLessEqual(m.peak["device"], 192)
            self.assertLessEqual(m.peak["host"], 384)
            self.assertLessEqual(m.pinned_peak, 96)
        finally:
            m.close()

    def test_request_cannot_allocate_past_its_promised_backing(self):
        m = self.manager
        self.assertTrue(m.reserve_request("a", 64))
        reservation = m.reserve_output(64, request_id="a")
        self.assertIsNone(m.reserve_output(1, request_id="a"))
        with self.assertRaises(BufferError):
            m.register(DataHandle("a", "overflow"), torch.ones(1))
        m.discard_output(reservation)
        self.assertIsNotNone(m.reserve_output(64, request_id="a"))
