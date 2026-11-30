"""Final CPU handoff must yield without giving up its source data ownership."""

import asyncio
import gc
import threading
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from monowire.models.h3.adapter import H3RequestAdapter
from monowire.models.h3.phase_utils import cpu_tree
from monowire.residency import DataHandle, RequestDataManager


class FinishHandoffTests(unittest.IsolatedAsyncioTestCase):
    def make_adapter(self, device="cpu"):
        manager = RequestDataManager(device, gpu_bytes=128, cpu_bytes=256, pinned_bytes=128)
        handle = DataHandle("request", "latents")
        value = torch.arange(8, dtype=torch.float32, device=device)
        if value.is_cuda:
            torch.cuda.synchronize()
        manager.register_many({handle: value, DataHandle("request", "static"): {}})
        state = SimpleNamespace(step_index=0, extra={"monowire_data_key": "request"})

        def decode(state):
            return SimpleNamespace(to_cpu=True, output={"latent": state.latents})

        adapter = H3RequestAdapter(SimpleNamespace(
            device=device, post_decode=decode, monowire_state_link=SimpleNamespace(manager=manager)))
        adapter._bind_managed = lambda state, latents, static: setattr(state, "latents", latents)
        adapter._unbind_managed = lambda state: setattr(state, "latents", None)
        return adapter, manager, handle, state

    async def test_handoff_keeps_sources_until_copy_finishes_including_cancel_and_failure(self):
        for cancel, fail in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(cancel=cancel, fail=fail):
                adapter, manager, handle, state = self.make_adapter()
                entered, leave = threading.Event(), threading.Event()
                threads, partials = [], []

                def copy(output):
                    threads.append(threading.get_ident())
                    entered.set()
                    if not leave.wait(3):
                        raise TimeoutError("CPU handoff test did not release worker")
                    if fail:
                        partial = torch.ones(8)
                        partials.append(weakref.ref(partial))
                        raise OSError("CPU handoff failed")
                    return cpu_tree(output)

                task = None
                try:
                    with (patch("monowire.models.h3.phase_utils.cpu_tree", copy),
                          patch("monowire.models.h3.io.ready_event",
                                side_effect=AssertionError("Managed handoff captured dispatch stream"))):
                        task = asyncio.create_task(adapter.finish(state))
                        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                        self.assertNotEqual(threads, [threading.get_ident()])
                        self.assertFalse(task.done())
                        self.assertEqual(manager.records[handle].copies["device"].readers, 1)
                        # A second ready request can still use the same manager.
                        other = DataHandle("other", "latents")
                        manager.register(other, torch.ones(8))
                        lease = manager.acquire(other, version=0)
                        self.assertIsNotNone(lease)
                        manager.release(lease)
                        manager.retire_request("other")
                        manager.retire_request("request")
                        self.assertEqual(manager.used["device"], 32)
                        if cancel:
                            for _ in range(2):
                                task.cancel()
                                await asyncio.sleep(0)
                                self.assertFalse(task.done())
                                self.assertEqual(manager.used["device"], 32)
                        leave.set()
                        if cancel:
                            with self.assertRaises(asyncio.CancelledError):
                                await task
                        elif fail:
                            with self.assertRaisesRegex(OSError, "CPU handoff failed"):
                                await task
                        else:
                            output = await task
                            torch.testing.assert_close(output.output["latent"], torch.arange(8).float())
                    manager.poll()
                    self.assertEqual(manager.used, {"device": 0, "host": 0})
                    self.assertIsNone(state.latents)
                    gc.collect()
                    self.assertTrue(all(ref() is None for ref in partials),
                                    "Failed handoff traceback retains temporary storage")
                finally:
                    leave.set()
                    if task is not None:
                        await asyncio.gather(task, return_exceptions=True)
                    await adapter.close()
                    manager.close()

    async def test_direct_decode_preserves_gpu_output_contract(self):
        adapter, manager, _, state = self.make_adapter()
        adapter.pipeline.post_decode = lambda state: SimpleNamespace(to_cpu=False, output=state.latents)
        try:
            with patch("monowire.models.h3.phase_utils.cpu_tree", side_effect=AssertionError("unexpected copy")):
                output = await adapter.finish(state)
            torch.testing.assert_close(output.output, torch.arange(8).float())
        finally:
            await adapter.close()
            manager.close()

    async def test_ingress_fallback_keeps_caller_dependency_and_background_handoff(self):
        adapter = H3RequestAdapter(SimpleNamespace(device="cpu", post_decode=lambda state:
            SimpleNamespace(to_cpu=True, output=torch.arange(8).float())))
        dispatch = threading.get_ident()

        def copy(output):
            self.assertNotEqual(threading.get_ident(), dispatch)
            return cpu_tree(output)

        try:
            with (patch("monowire.models.h3.phase_utils.cpu_tree", copy),
                  patch("monowire.models.h3.io.ready_event", return_value=None) as dependency):
                result = await adapter.finish(SimpleNamespace())
            dependency.assert_called_once_with(torch.device("cpu"))
            torch.testing.assert_close(result.output, torch.arange(8).float())
        finally:
            await adapter.close()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_ready_latent_handoff_does_not_wait_for_unrelated_dispatch_work(self):
        adapter, manager, handle, state = self.make_adapter("cuda:0")
        try:
            # Warm the actual codec and D2H path before testing its dependencies.
            await adapter.finish(state)
            torch.cuda.synchronize()
            torch.cuda._sleep(500_000_000)
            prior = torch.cuda.Event()
            prior.record()
            output = await adapter.finish(state)
            self.assertFalse(prior.query(), "Ready latent handoff inherited unrelated DiT work")
            self.assertEqual(output.output["latent"].device.type, "cpu")
            torch.testing.assert_close(output.output["latent"], torch.arange(8).float())
            # Finishing must not pin the source to the unrelated compute event.
            manager.retire_request(handle.request_id)
            self.assertEqual(manager.used["device"], 0)
        finally:
            await adapter.close()
            manager.close()
            torch.cuda.synchronize()
