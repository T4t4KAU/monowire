"""Scheduler cancellation/failure must terminate waits before draining GPU work."""

import asyncio
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import torch

from monowire.continuous import ContinuousScheduler, PreparedStep, _Request
from monowire.device_memory import DeviceMemoryLimits, DeviceMemoryPool
from monowire.models.h3.adapter import H3RequestAdapter, _StateAdmissionPending
from monowire.residency import DataHandle, RequestDataManager


class Event:
    done = False

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


class TailLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_initial_staging_does_not_starve_eviction_needed_for_admission(self):
        m = RequestDataManager("cpu", gpu_bytes=4096, cpu_bytes=32768, pinned_bytes=4096)
        adapter = H3RequestAdapter(SimpleNamespace(
            device="cpu", monowire_state_link=SimpleNamespace(manager=m),
            transformer=SimpleNamespace(arch=SimpleNamespace(time_embed_dim=1))))
        state = SimpleNamespace(request_id="new", extra={})
        context = dict(latent_t=1, latent_h=2, latent_w=2, audio_t=1, text_embeddings=torch.ones(1, 1))
        m.register(DataHandle("old", "data"), torch.ones(1024))
        try:
            async def admit():
                while True:
                    try:
                        adapter._reserve_initial_state(state, context)
                        return
                    except _StateAdmissionPending:
                        await asyncio.sleep(.001)
            await asyncio.wait_for(admit(), 2)
            self.assertIn("monowire_initial_reservation", state.extra)
            self.assertIn("host", m.records[DataHandle("old", "data")].copies)
            self.assertLessEqual(m.pinned_peak, m.pinned_limit)
        finally:
            await adapter.close()
            m.close()

    async def test_shared_credit_waits_for_retirement_even_when_admission_failed(self):
        for failed_admission in (False, True):
            with self.subTest(failed_admission=failed_admission):
                pool = DeviceMemoryPool("cpu", DeviceMemoryLimits(
                    workspace_bytes=64, headroom_bytes=64, progress_bytes=128,
                    dictionary_bytes=32), available=lambda: 8192)
                m = RequestDataManager("cpu", gpu_bytes=4096, cpu_bytes=8192, pinned_bytes=4096)
                adapter = H3RequestAdapter(SimpleNamespace(
                    device="cpu", monowire_memory_pool=pool, monowire_state_link=SimpleNamespace(manager=m),
                    transformer=SimpleNamespace(arch=SimpleNamespace(time_embed_dim=1))))
                state = SimpleNamespace(request_id="a", extra={})
                adapter._reserve_initial_state(state, dict(
                    latent_t=1, latent_h=2, latent_w=2, audio_t=1, text_embeddings=torch.ones(1, 1)))
                key = state.extra["monowire_data_key"]
                h = DataHandle(key, "latents")
                m.register_many({h: torch.ones(8)}, reservation=state.extra.pop("monowire_initial_reservation"))
                m.release_staging(state.extra.pop("monowire_initial_staging"))
                gate, compute = threading.Event(), Event()
                original = m._copy

                def delayed(*args):
                    gate.wait(3)
                    return original(*args)

                def release(state):
                    m.retire_request(state.extra["monowire_data_key"])
                    state.extra.clear()

                m._copy = delayed
                adapter.release = release
                m.prefetch(h, version=0, location="host")
                migration = m.records[h].pending["host"][0]
                loop = asyncio.get_running_loop()
                executor = SimpleNamespace(start=lambda **_: loop.create_future(), can_submit=True)
                scheduler = ContinuousScheduler(adapter, executor)
                request = _Request("a", None, loop.create_future(), state=state,
                                   memory_lease=pool.try_reserve(pool.normal_capacity))
                scheduler.active["a"] = request
                if failed_admission:
                    # admit() cleans its local state before raising; the scheduler
                    # never receives that state but still owns the shared credit.
                    release(state)
                    request.state = None
                try:
                    with patch("monowire.models.h3.adapter.ready_event", return_value=compute):
                        scheduler._release(request)
                    self.assertFalse(adapter._memory_keys)
                    self.assertIsNone(pool.try_reserve(1))
                    gate.set()
                    await asyncio.wait_for(asyncio.wrap_future(migration), 1)
                    adapter.poll()
                    self.assertFalse(m.records)
                    self.assertIsNone(pool.try_reserve(1), "Compute still owns the request credit")
                    # Idle scheduler polling must free capacity; no new admission
                    # may be necessary to poll a manager holding the last credit.
                    scheduler.start()
                    compute.done = True
                    async def released():
                        while pool.used["normal"]:
                            await asyncio.sleep(0.001)
                    await asyncio.wait_for(released(), 1)
                    replacement = pool.try_reserve(pool.normal_capacity)
                    self.assertIsNotNone(replacement)
                    replacement.close()
                    self.assertFalse(m.retirement_credits)
                finally:
                    gate.set()
                    compute.done = True
                    await scheduler.close()
                    await adapter.close()
                    m.close()
                    pool.drain()

    async def test_cancelled_admission_releases_lock_without_failing_scheduler(self):
        m = RequestDataManager("cpu", gpu_bytes=4096, cpu_bytes=4096, pinned_bytes=4096)
        m.reserve_request("running", 4096)
        waiting = asyncio.Event()
        context = dict(latent_t=1, latent_h=2, latent_w=2, audio_t=1, text_embeddings=torch.ones(1, 1))

        def encode(state, *, prepared_context, before_denoise):
            before_denoise(context)
            return state

        adapter = H3RequestAdapter(SimpleNamespace(
            device="cpu", load_text_encoder=True, load_vae_encoder=True,
            _extract_prompt=lambda prompt: ("", {}), _resolve_task=lambda *args, **kw: "t2va", monowire_state_link=SimpleNamespace(manager=m), prepare_encode=encode,
            transformer=SimpleNamespace(arch=SimpleNamespace(time_embed_dim=1))))
        async def admit(key, value):
            state = SimpleNamespace(request_id=key, extra={}, prompt={}, sampling=SimpleNamespace(extra_args={}))
            waiting.set()
            try:
                return await adapter._encode_managed(state)
            except BaseException:
                m.retire_request(state.extra.get("monowire_data_key", key))
                raise

        adapter.admit = admit
        loop = asyncio.get_running_loop()
        executor = SimpleNamespace(start=lambda **_: loop.create_future(), can_submit=True)
        scheduler = ContinuousScheduler(adapter, executor)
        result = scheduler.submit("cancelled", None)
        try:
            await waiting.wait()
            await asyncio.sleep(0.02)
            self.assertTrue(adapter.admission_lock.locked())
            self.assertTrue(scheduler.cancel("cancelled"))
            async def released():
                while scheduler.active:
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(released(), 1)
            self.assertTrue(result.cancelled())
            self.assertFalse(adapter.admission_lock.locked())
            self.assertFalse(scheduler.failure_signal.done())
            self.assertFalse(scheduler.io_tasks)
            self.assertEqual(m.backing, {"running": 4096})
        finally:
            await scheduler.close()
            await adapter.close()
            m.close()

    async def test_cancelled_unready_request_retires_without_prefetch(self):
        m = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=256, pinned_bytes=128)
        event = Event()
        h = DataHandle("a", "latents")
        m.register(h, torch.ones(8), ready=event)
        self.assertIsNone(m.acquire_many({h: 0}, output_bytes=32))
        released = []

        def release(state):
            released.append(state)
            m.retire_request(state)

        adapter = SimpleNamespace(ready_to_prepare=lambda _: False, release=release)
        scheduler = ContinuousScheduler(adapter, SimpleNamespace())
        future = asyncio.get_running_loop().create_future()
        request = _Request("a", None, future, state="a")
        scheduler.active["a"] = request
        scheduler.ingress["group"] = deque([(request, PreparedStep("a", 0, False, "group", None))])
        future.cancel()
        try:
            scheduler._prepare_batch()
            self.assertEqual(released, ["a"])
            self.assertFalse(scheduler.active)
            self.assertFalse(scheduler.ingress)
            self.assertIsNone(m.prefetch_claim)
            # Logical retirement must still protect the unfinished GPU use.
            self.assertIn(h, m.records)
        finally:
            m.close()

    async def test_failure_aborts_decode_prefetch_before_waiting_for_io(self):
        m = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=256, pinned_bytes=128)
        event = Event()
        m.register(DataHandle("a", "latents"), torch.ones(8), ready=event)
        m.register(DataHandle("a", "static"), torch.ones(8))
        m.register(DataHandle("b", "latents"), torch.ones(8))
        m.register(DataHandle("b", "static"), torch.ones(8), location="host")
        self.assertIsNone(m.acquire_many({DataHandle("a", "latents"): 0,
                                         DataHandle("a", "static"): 0}, output_bytes=32))
        event.done = True
        adapter = H3RequestAdapter(SimpleNamespace(device="cpu"))
        adapter.state_link = SimpleNamespace(manager=m)
        adapter.release = lambda state: m.retire_request(state.extra["monowire_data_key"])
        scheduler = ContinuousScheduler(adapter, SimpleNamespace())
        loop = asyncio.get_running_loop()
        scheduler.failure_signal = loop.create_future()
        requests = []
        for key in ("a", "b"):
            state = SimpleNamespace(step_index=0, extra={"monowire_data_key": key})
            request = _Request(key, None, loop.create_future(), state=state)
            requests.append(request)
            scheduler.active[key] = request
        finish = asyncio.create_task(adapter.finish(requests[1].state))
        scheduler.io_tasks[finish] = (requests[1], "finish")
        try:
            await asyncio.sleep(0.01)
            self.assertFalse(finish.done())
            await asyncio.wait_for(scheduler._drain_failed(OSError("communication failed")), 1)
            self.assertTrue(finish.done())
            self.assertIsInstance(finish.exception(), RuntimeError)
            self.assertIsNone(m.prefetch_claim)
            self.assertEqual(m.used, {"device": 0, "host": 0})
            for request in requests:
                self.assertIn("communication failed", str(request.future.exception()))
        finally:
            await adapter.close()
            m.close()

    async def test_abort_preserves_an_issued_copy_until_it_finishes(self):
        import threading

        m = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=256, pinned_bytes=128)
        h = DataHandle("a", "latents")
        m.register(h, torch.ones(8))
        gate = threading.Event()
        original = m._copy

        def delayed(*args):
            gate.wait(2)
            return original(*args)

        m._copy = delayed
        try:
            m.prefetch(h, version=0, location="host")
            m.abort_waiters(OSError("communication failed"))
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                m.acquire_many({h: 0})
            m.retire_request("a")
            self.assertIn(h, m.records)
            self.assertEqual(m.pinned_used, 32)
        finally:
            gate.set()
            m.close()
        self.assertEqual(m.used, {"device": 0, "host": 0})
        self.assertEqual(m.pinned_used, 0)
