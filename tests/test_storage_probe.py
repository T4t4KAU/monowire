"""Sampling must not become an unaccounted owner during retirement/eviction."""

import gc
import threading
import time
import unittest
import weakref
from unittest.mock import patch

import torch

from benchmark.video_production.storage_probe import storage_probe
from monowire.residency import DataHandle, RequestDataManager


class SamplingObserver:
    interval = 10

    def __init__(self):
        self.entered, self.resume = threading.Event(), threading.Event()
        self.events = []

    def memory(self, *args):
        pass

    def emit(self, event, **values):
        self.events.append((event, values))
        if event == "request_storage":
            self.entered.set()
            if not self.resume.wait(5):
                raise TimeoutError("Sampling test gate timed out")

    def storage_snapshot(self, label, details):
        self.events.append((label, details))


class StorageProbeTests(unittest.TestCase):
    def check_release_while_logging(self, device, evict):
        observer = SamplingObserver()
        errors = []

        def sample():
            try:
                observer.memory()
            except BaseException as error:
                errors.append(error)

        with storage_probe(observer):
            manager = RequestDataManager(device, gpu_bytes=32, cpu_bytes=64, pinned_bytes=32)
            old_handle = DataHandle("old", "latent")
            tensor = torch.ones(8, device=device)
            reference = weakref.ref(tensor)
            if tensor.is_cuda:
                torch.cuda.synchronize()
            manager.register(old_handle, tensor)
            del tensor
            worker = threading.Thread(target=sample)
            try:
                if evict:
                    deadline = time.monotonic() + 3
                    while not manager.prefetch(old_handle, version=0, location="host"):
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.001)
                worker.start()
                self.assertTrue(observer.entered.wait(3))
                if evict:
                    self.assertTrue(manager.evict(old_handle))
                else:
                    manager.retire_request("old")
                gc.collect()
                self.assertEqual(manager.used["device"], 0)
                self.assertIsNone(reference(), "Logger retains storage after its capacity was returned")
                manager.register(DataHandle("new", "latent"), torch.zeros(8, device=device))
                self.assertEqual(manager.used["device"], 32)
            finally:
                observer.resume.set()
                if worker.ident is not None:
                    worker.join(5)
                manager.close()
            self.assertFalse(worker.is_alive())
            self.assertFalse(errors, errors)
            # The original snapshot remains usable even after payloads retire.
            metadata = observer.events[-1][1]
            self.assertGreaterEqual(sum(metadata["unique_bytes"].values()), 32)

    def test_physical_residency_deduplicates_views_across_records(self):
        from benchmark.video_production.storage_probe import _snapshot

        manager = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=128, pinned_bytes=64)
        tensor = torch.ones(8)
        try:
            manager.register(DataHandle("a", "x"), tensor)
            manager.register(DataHandle("b", "x"), tensor[1:])
            with manager.lock:
                sample, _ = _snapshot(manager)
            self.assertEqual(sample["physical_resident_bytes"], {"device": 32, "host": 0})
            self.assertEqual(sum(r["bytes"] for r in sample["replicas"]), 64)
        finally:
            manager.close()

    def test_retirement_during_logging_releases_storage(self):
        self.check_release_while_logging("cpu", evict=False)

    def test_eviction_during_logging_releases_storage(self):
        self.check_release_while_logging("cpu", evict=True)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda_sampling_does_not_hold_evicted_storage(self):
        for evict in (False, True):
            with self.subTest(evict=evict):
                self.check_release_while_logging("cuda:0", evict)

    def test_failed_metadata_collection_does_not_keep_storage_in_traceback(self):
        observer = SamplingObserver()
        with storage_probe(observer):
            manager = RequestDataManager("cpu", gpu_bytes=32, cpu_bytes=64, pinned_bytes=32)
            tensor = torch.ones(8)
            reference = weakref.ref(tensor)
            manager.register(DataHandle("old", "latent"), tensor)
            del tensor

            def fail(roots):
                raise RuntimeError("metadata failed")

            try:
                with patch("benchmark.video_production.telemetry.tensor_metadata", fail):
                    try:
                        observer.memory()
                    except RuntimeError as error:
                        retained_error = error
                    else:
                        self.fail("Expected metadata failure")
                manager.retire_request("old")
                gc.collect()
                self.assertEqual(str(retained_error), "metadata failed")
                self.assertIsNone(reference())
                self.assertEqual(manager.used["device"], 0)
            finally:
                manager.close()
