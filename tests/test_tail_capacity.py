"""Progress and cleanup regressions for the tail state capacity domain."""

import asyncio
import gc
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from monowire.buffers import ReceiveBuffers
from monowire.channels import BufferedSender, TensorChannel, _decode, _encode, _spec_bytes
from monowire.device_memory import DeviceMemoryLimits, DeviceMemoryPool
from monowire.models.h3.adapter import H3RequestAdapter
from monowire.models.h3.tail import StateReception, TailUpdates
from monowire.models.h3.update import UpdateResult
from monowire.residency import DataHandle, RequestDataManager
from monowire.tensor_payload import TensorParts


class TailCapacityTests(unittest.TestCase):
    def test_receive_error_releases_write_and_drops_failed_frame_after_completion(self):
        from monowire.channels import ReceivedMessage
        for failure_site in ("synchronize", "reap"):
            with self.subTest(failure_site=failure_site):
                manager = RequestDataManager("cpu", gpu_bytes=64, cpu_bytes=128, pinned_bytes=64)
                manager.reserve_request("r", 128)
                event_done = threading.Event()
                references = []
                def fail():
                    raise OSError("completion failed")
                def receive():
                    tensor = torch.ones(16)
                    references.append(weakref.ref(tensor))
                    token = manager.reserve_output(64, request_id="r")
                    event = SimpleNamespace(query=event_done.is_set,
                                            synchronize=fail if failure_site == "synchronize" else event_done.set)
                    return ReceivedMessage({"initial": tensor}, event, StateReception(manager, token))
                tail = object.__new__(TailUpdates)
                tail.device, tail.manager = "cpu", manager
                tail.channel = SimpleNamespace(recv=receive, inflight=SimpleNamespace(reap=fail))
                tail._receive()
                self.assertIsInstance(tail.failure, OSError)
                self.assertFalse(manager.writes)
                if not event_done.is_set():
                    self.assertEqual(manager.used["device"], 64)
                    self.assertIsNotNone(references[0]())
                event_done.set()
                manager.retire_request("r")
                manager.close()
                gc.collect()
                self.assertEqual(manager.used["device"], 0)
                self.assertIsNone(references[0]())

    def test_idle_sender_drops_aliases_before_state_budget_is_reused(self):
        for shared_channel in (False, True):
            for retire in (False, True):
                with self.subTest(shared_channel=shared_channel, retire=retire):
                    pool = DeviceMemoryPool("cpu", DeviceMemoryLimits(
                        workspace_bytes=64, headroom_bytes=64, progress_bytes=512,
                        dictionary_bytes=32, buffer_alignment=8), available=lambda: 4096)
                    manager = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=256,
                                                 pinned_bytes=128)
                    channel = TensorChannel(0, 1, None, None, "cpu", byte_capacity=256,
                                            memory_pool=pool if shared_channel else None)
                    submitted, done, waits = threading.Event(), threading.Event(), []
                    event = SimpleNamespace(query=done.is_set,
                                            synchronize=lambda: (waits.append(True), done.set()))
                    handle = DataHandle("old", "latents")
                    tensor = torch.ones(32)
                    reference = weakref.ref(tensor)
                    manager.register(handle, tensor)
                    del tensor
                    lease = manager.acquire(handle, version=0)
                    credit = pool.try_reserve(128)

                    def released(completion):
                        manager.release(lease, event=completion)
                        submitted.set()

                    def transfer(tensors, operation, peer, works):
                        # Communication work can itself retain tensor aliases.
                        works.append(SimpleNamespace(tensors=tensors))

                    def approve(values, **kwargs):
                        values[0] = True

                    with (patch("monowire.channels.dist.send_object_list", new=lambda *a, **k: None),
                          patch("monowire.channels.dist.recv_object_list", new=approve),
                          patch("monowire.channels.ready_event", return_value=event),
                          patch.object(channel, "_transfer", new=transfer)):
                        sender = BufferedSender(channel, 2)
                        try:
                            sender.submit({"initial": lease.value}, on_sent=released)
                            self.assertTrue(submitted.wait(2))
                            if retire:
                                manager.retire_request("old", credit=credit)
                            else:
                                self.assertFalse(manager.evict(handle))
                            self.assertIsNone(manager.reserve_output(128))
                            self.assertEqual(manager.used["device"], 128)
                            self.assertIsNotNone(reference())
                            self.assertFalse(credit.closed)
                            done.set()
                            deadline = time.monotonic() + 2
                            if retire:
                                manager.poll()
                                self.assertTrue(credit.closed)
                            else:
                                while not manager.evict(handle):
                                    self.assertLess(time.monotonic(), deadline)
                                    time.sleep(0.001)
                            # No next send, heartbeat, or explicit channel reap.
                            # Even its queued completion holder must have let go.
                            retained = pool.retired if shared_channel else channel.inflight.pending
                            self.assertTrue(retained)
                            gc.collect()
                            self.assertIsNone(reference())
                            manager.register(DataHandle("new", "latents"), torch.zeros(32))
                            self.assertEqual(manager.used["device"], 128)
                            self.assertFalse(waits, "Eviction must not introduce a GPU host wait")
                        finally:
                            done.set()
                            sender.close()
                            manager.close()
                            credit.close()
                            pool.drain()

    def test_failed_sender_releases_aliases_after_issued_work_and_abandoned_messages(self):
        manager = RequestDataManager("cpu", gpu_bytes=128, cpu_bytes=256, pinned_bytes=128)
        channel = TensorChannel(0, 1, None, None, "cpu", byte_capacity=256)
        entered, fail, failed, done = (threading.Event() for _ in range(4))
        event = SimpleNamespace(query=done.is_set, synchronize=done.set)
        leases, references, callbacks = [], [], []
        for key in ("issued", "queued"):
            tensor = torch.ones(16)
            references.append(weakref.ref(tensor))
            handle = DataHandle(key, "latents")
            manager.register(handle, tensor)
            leases.append(manager.acquire(handle, version=0))
        del tensor

        def transfer(tensors, operation, peer, works):
            works.append(SimpleNamespace(tensors=tensors))
            entered.set()
            if not fail.wait(2):
                raise TimeoutError("test did not release sender")
            # Both the group and leaf traceback can otherwise retain tensors.
            try:
                raise OSError("transfer failed")
            except OSError as error:
                raise ExceptionGroup("send failed", [error]) from error

        def released(index, completion):
            callbacks.append(index)
            manager.release(leases[index], event=completion)

        with (patch("monowire.channels.dist.send_object_list", new=lambda *a, **k: None),
              patch("monowire.channels.ready_event", return_value=event),
              patch.object(channel, "_transfer", new=transfer)):
            sender = BufferedSender(channel, 2, on_error=lambda _: failed.set())
            try:
                sender.submit({"initial": leases[0].value},
                              on_sent=lambda completion: released(0, completion))
                self.assertTrue(entered.wait(2))
                sender.submit({"initial": leases[1].value},
                              on_sent=lambda completion: released(1, completion))
                fail.set()
                self.assertTrue(failed.wait(2))
                self.assertEqual(callbacks, [0, 1])
                manager.retire_request("issued")
                manager.retire_request("queued")
                gc.collect()
                self.assertIsNotNone(references[0]())
                self.assertIsNone(references[1]())
                self.assertEqual(manager.used["device"], 64)
                done.set()
                manager.poll()
                gc.collect()
                self.assertTrue(all(reference() is None for reference in references))
                self.assertEqual(manager.used["device"], 0)
                self.assertIsInstance(sender.error, ExceptionGroup)
                self.assertIn("transfer failed", str(sender.error.exceptions[0]))
            finally:
                fail.set()
                done.set()
                with self.assertRaisesRegex(RuntimeError, "sender failed"):
                    sender.close()
                channel.drain()
                manager.close()

    def test_close_drains_failed_migrations_and_returns_shared_quota(self):
        pool = DeviceMemoryPool("cpu", DeviceMemoryLimits(
            workspace_bytes=64, headroom_bytes=64, progress_bytes=512,
            dictionary_bytes=32, buffer_alignment=8), available=lambda: 4096)
        manager = RequestDataManager("cpu", gpu_bytes=256, cpu_bytes=256,
                                     pinned_bytes=256, pool=pool)
        gate = threading.Event()

        def fail(*_):
            gate.wait(3)
            raise OSError("migration failed")

        manager._copy = fail
        for key in ("a", "b"):
            manager.register(DataHandle(key, "state"), torch.ones(8))
        manager.reserve_output(32)
        for key in ("a", "b"):
            manager.prefetch(DataHandle(key, "state"), version=0, location="host")
        # Per-request ingress credit must also be returned after failed copies
        # have been removed; it must not leak when poll raises during shutdown.
        credit = pool.try_reserve(64)
        manager.retire_request("a", credit=credit)
        gate.set()
        with self.assertRaises(ExceptionGroup) as raised:
            manager.close()
        self.assertEqual(len(raised.exception.exceptions), 2)
        self.assertTrue(all(isinstance(error, OSError) for error in raised.exception.exceptions))
        self.assertEqual(manager.used, {"device": 0, "host": 0})
        self.assertEqual(manager.pinned_used, 0)
        self.assertFalse(manager.writes)
        self.assertFalse(manager.records)
        self.assertFalse(manager.retirement_credits)
        self.assertEqual(pool.used["normal"], 0)

    def test_shared_pool_reserves_state_before_default_arena(self):
        pool = DeviceMemoryPool("cpu", DeviceMemoryLimits(
            workspace_bytes=64, headroom_bytes=64, progress_bytes=512,
            dictionary_bytes=32, buffer_alignment=8), available=lambda: 4096)
        manager = RequestDataManager("cpu", gpu_bytes=256, cpu_bytes=256,
                                     pinned_bytes=256, pool=pool)
        arena = ReceiveBuffers(pool)
        try:
            # The default arena occupies the rest of normal capacity. State
            # allocations must still succeed inside their protected domain.
            self.assertLess(pool.capacities["normal"] - pool.used["normal"], 24)
            handle = DataHandle("r", "latents")
            reservation = manager.reserve_output(64)
            manager.register_many({handle: torch.ones(16)}, reservation=reservation)
            acquired = manager.acquire_many({handle: 0}, output_bytes=64)
            self.assertIsNotNone(acquired)
            leases, output = acquired
            manager.release(leases[0])
            manager.publish(handle, torch.zeros(16), previous_version=0, version=1,
                            reservation=output)
        finally:
            manager.close()
            arena.close()
        self.assertEqual(pool.used["normal"], 0)

    def test_healthy_tail_wait_sends_progress_and_can_still_be_closed(self):
        manager = RequestDataManager("cpu", gpu_bytes=32, cpu_bytes=64, pinned_bytes=32)
        message = dict(key="r", initial=torch.ones(1), static={}, context={}, adaln_key=None,
                       schedule={}, ticket=0, final=False, backing_bytes=16)
        channel = SimpleNamespace(dictionary=None, admission_pending=Mock())
        tail = SimpleNamespace(channel=channel, manager=manager, closing=threading.Event())
        clock = [0]
        try:
            for closing in (False, True):
                token = manager.reserve_output(32)
                def heartbeat():
                    manager.discard_output(token)
                    if closing:
                        tail.closing.set()
                channel.admission_pending.side_effect = heartbeat
                def tick():
                    clock[0] += 200
                    return clock[0]
                with patch("monowire.models.h3.tail.time.monotonic", side_effect=tick):
                    spec = _encode(message, [])
                    if closing:
                        with self.assertRaises(TimeoutError):
                            TailUpdates._admit_receive(tail, spec)
                    else:
                        TailUpdates._admit_receive(tail, spec).close()
                manager.retire_request("r")
            self.assertEqual(channel.admission_pending.call_count, 2)
        finally:
            manager.close()

    def test_sender_waits_through_capacity_heartbeats(self):
        channel = TensorChannel(0, 1, None, None, "cpu")
        channel.admission_protocol = True
        for final in (True, "closing"):
            replies = iter((None, None, final))
            def receive(reply, **kwargs):
                reply[0] = next(replies)
            with (patch("torch.distributed.send_object_list"),
                  patch("torch.distributed.recv_object_list", side_effect=receive) as recv,
                  patch.object(channel, "_transfer") as transfer):
                if final is True:
                    channel.send({"payload": torch.ones(1)})
                    transfer.assert_called_once()
                else:
                    with self.assertRaisesRegex(RuntimeError, "closing"):
                        channel.send({"payload": torch.ones(1)})
                    transfer.assert_not_called()
                self.assertEqual(recv.call_count, 3)
        channel.drain()

    def test_receive_reserves_before_decode_and_rolls_back_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                manager = RequestDataManager("cpu", gpu_bytes=64, cpu_bytes=64, pinned_bytes=64)
                channel = TensorChannel(0, 1, None, None, "cpu", byte_capacity=128)
                channel.admission_protocol = True
                payload = {"value": torch.ones(8)}
                spec = _encode(payload, [])
                channel.receive_admission = lambda s: StateReception(
                    manager, manager.reserve_output(_spec_bytes(s, channel.dictionary)))

                def receive_metadata(values, **kwargs):
                    values[0] = spec

                def decode(*args, **kwargs):
                    self.assertEqual(manager.used["device"], 32)
                    if fail:
                        raise RuntimeError("allocation failed")
                    return _decode(*args, **kwargs)

                try:
                    with (patch("monowire.channels.dist.recv_object_list", receive_metadata),
                          patch("monowire.channels.dist.send_object_list"),
                          patch("monowire.channels._decode", side_effect=decode),
                          patch.object(channel, "_transfer")):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                                channel.recv()
                        else:
                            received = channel.recv()
                            received.admission.close(value=received.value)
                    self.assertEqual(manager.used["device"], 0)
                finally:
                    manager.close()

    def test_failed_receive_keeps_inflight_storage_but_not_traceback_aliases(self):
        for phase in ("decode", "transfer"):
            with self.subTest(phase=phase):
                manager = RequestDataManager("cpu", gpu_bytes=64, cpu_bytes=64, pinned_bytes=64)
                channel = TensorChannel(0, 1, None, None, "cpu", byte_capacity=128)
                channel.admission_protocol = True
                # Exercise all recursive container decoders on the failure path.
                spec = _encode({"value": ([TensorParts((torch.ones(8),))],)}, [])
                channel.receive_admission = lambda s: StateReception(
                    manager, manager.reserve_output(_spec_bytes(s, channel.dictionary)))
                references = []
                done = threading.Event()
                event = SimpleNamespace(query=done.is_set, synchronize=done.set)

                def receive_metadata(values, **kwargs):
                    values[0] = spec

                def fail():
                    try:
                        raise OSError("receive failed after allocation")
                    except OSError as error:
                        raise ExceptionGroup("receive failed", [error]) from error

                def decode(*args, **kwargs):
                    value = _decode(*args, **kwargs)
                    if isinstance(value, torch.Tensor):
                        references.append(weakref.ref(value))
                        if phase == "decode":
                            fail()
                    return value

                def transfer(tensors, operation, peer, works):
                    works.append(SimpleNamespace(tensors=tensors))
                    fail()

                tail = object.__new__(TailUpdates)
                tail.device, tail.channel, tail.failure = torch.device("cpu"), channel, None
                try:
                    with (patch("monowire.channels.dist.recv_object_list", receive_metadata),
                          patch("monowire.channels.dist.send_object_list", lambda *a, **k: None),
                          patch("monowire.channels._decode", decode),
                          patch("monowire.channels.ready_event", return_value=event),
                          patch.object(channel, "_transfer", transfer)):
                        tail._receive()
                    self.assertIsInstance(tail.failure, ExceptionGroup)
                    self.assertIs(tail.failure.exceptions[0], tail.failure.__cause__)
                    self.assertEqual(str(tail.failure.__cause__), "receive failed after allocation")
                    gc.collect()
                    self.assertEqual(manager.used["device"], 32)
                    self.assertTrue(all(ref() is not None for ref in references))
                    self.assertFalse(done.is_set(), "Failure cleanup must not wait on the device")
                    done.set()
                    channel.inflight.reap()
                    manager.poll()
                    gc.collect()
                    self.assertEqual(manager.used, {"device": 0, "host": 0})
                    self.assertFalse(channel.inflight.pending)
                    self.assertTrue(all(ref() is None for ref in references),
                                    "Saved receive failure still owns retired storage")
                finally:
                    done.set()
                    channel.drain()
                    manager.close()

    def test_initial_admission_waits_before_latent_construction(self):
        manager = RequestDataManager("cpu", gpu_bytes=4096, cpu_bytes=4096, pinned_bytes=4096)
        blocker = manager.reserve_output(4096)
        state = SimpleNamespace(extra={}, prompt={}, sampling=SimpleNamespace(extra_args={}))
        constructed = threading.Event()
        context = dict(latent_t=1, latent_h=2, latent_w=2, audio_t=1,
                       text_embeddings=torch.ones(1, 1))
        preparations = []

        def encode(state, *, prepared_context, before_denoise):
            if prepared_context is None:
                preparations.append(True)
                prepared_context = context
            before_denoise(prepared_context)
            constructed.set()
            state.latents = torch.ones(1, 96)
            return state

        adapter = H3RequestAdapter(SimpleNamespace(
            device="cpu", load_text_encoder=True, load_vae_encoder=True,
            _extract_prompt=lambda prompt: ("", {}), _resolve_task=lambda *args, **kw: "t2va", prepare_encode=encode, monowire_state_link=SimpleNamespace(manager=manager),
            transformer=SimpleNamespace(arch=SimpleNamespace(time_embed_dim=1))))

        async def run():
            try:
                pending = asyncio.create_task(adapter._encode_managed(state))
                await asyncio.sleep(0.03)
                self.assertFalse(constructed.is_set())
                # Decode/release on the same codec worker must remain possible
                # while admission waits. Otherwise the single worker deadlocks.
                await asyncio.wait_for(adapter.io.run(manager.discard_output, blocker), 1)
                await asyncio.wait_for(pending, 3)
                self.assertEqual(len(preparations), 1)
                reservation = state.extra["monowire_initial_reservation"]
                self.assertGreater(reservation.size, 0)
                self.assertLessEqual(manager.peak["device"], 4096)
                manager.discard_output(reservation)
            finally:
                await adapter.close()

        try:
            asyncio.run(run())
        finally:
            manager.close()

    def test_cpu_backpressure_does_not_use_shutdown_deadline(self):
        manager = RequestDataManager("cpu", gpu_bytes=4096, cpu_bytes=4096, pinned_bytes=4096)
        manager.reserve_request("running", 4096)
        state = SimpleNamespace(extra={}, prompt={}, sampling=SimpleNamespace(extra_args={}))
        context = dict(latent_t=1, latent_h=2, latent_w=2, audio_t=1,
                       text_embeddings=torch.ones(1, 1))
        prepared = threading.Event()
        calls = []

        def encode(state, *, prepared_context, before_denoise):
            calls.append(prepared_context)
            prepared.set()
            before_denoise(context)
            return state

        adapter = H3RequestAdapter(SimpleNamespace(
            device="cpu", load_text_encoder=True, load_vae_encoder=True,
            _extract_prompt=lambda prompt: ("", {}), _resolve_task=lambda *args, **kw: "t2va", prepare_encode=encode, monowire_state_link=SimpleNamespace(manager=manager),
            transformer=SimpleNamespace(arch=SimpleNamespace(time_embed_dim=1))))

        async def run():
            pending = asyncio.create_task(adapter._encode_managed(state))
            try:
                await asyncio.wait_for(asyncio.to_thread(prepared.wait, 1), 2)
                await asyncio.sleep(0.05)
                self.assertFalse(pending.done(), "Healthy backpressure must not time out")
                manager.retire_request("running")
                await asyncio.wait_for(pending, 1)
                self.assertEqual(len(calls), 2)
                self.assertIs(calls[1], context)
                manager.discard_output(state.extra["monowire_initial_reservation"])
            finally:
                if not pending.done():
                    pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
                await adapter.close()

        try:
            with patch("monowire.channels.SHUTDOWN_TIMEOUT", 0.01):
                asyncio.run(run())
        finally:
            manager.close()

    def test_close_before_replica_service_starts(self):
        channel = SimpleNamespace()
        config = SimpleNamespace(state_gpu_bytes=256, state_cpu_bytes=256, state_pinned_bytes=256)
        tail = TailUpdates(SimpleNamespace(pp_group=SimpleNamespace(device="cpu")), channel,
                           config, start_receiver=False)
        self.assertIsNone(tail.receiver.ident)
        tail.close()
        self.assertTrue(tail.manager.closed)
        self.assertFalse(tail.receiver.is_alive())

    def test_failed_feedback_still_retires_and_closes_all_state(self):
        manager = RequestDataManager("cpu", gpu_bytes=256, cpu_bytes=256, pinned_bytes=256)
        key = "failed"
        latents = {name: torch.ones(3, 2) for name in ("video", "audio")}
        lh, sh, ch = (DataHandle(key, name) for name in ("latents", "static", "context:0"))
        manager.register_many({lh: latents, sh: {}, ch: {"final": False}})
        leases, reservation = manager.acquire_many({lh: 0, sh: 0, ch: 0}, output_bytes=48)
        manager.release(leases[2])
        manager.retire(ch)
        tail = object.__new__(TailUpdates)
        tail.manager = manager
        tail.worker = ThreadPoolExecutor(max_workers=1)
        tail.status_stream = None
        tail.lock = threading.RLock()
        tail.closing = threading.Event()
        tail.expected = {key: 0}
        tail.contexts = {}
        tail.context_peak = 0
        tail.ready_leases = {}
        tail.receiver = SimpleNamespace(ident=1, join=Mock(), is_alive=lambda: False)
        class FailedSender:
            def submit(self, *args, **kwargs):
                # No Mock call history: only the error/Future may retain payloads.
                raise OSError("feedback broken")

        sender = FailedSender()
        result = UpdateResult(torch.zeros(3, 2), torch.zeros(3, 2), torch.tensor(0))
        references = [weakref.ref(result.video), weakref.ref(result.audio)]
        future = tail.worker.submit(tail._complete, (key, 0), (0, 1, 6), {"final": False},
                                    (*leases[:2], reservation, leases[2]), result, None,
                                    {}, sender, None)
        del result
        tail.completions = {future}
        with self.assertRaises(ExceptionGroup) as caught:
            tail.close()
        self.assertTrue(manager.closed)
        self.assertEqual(manager.used, {"device": 0, "host": 0})
        self.assertFalse(manager.writes)
        self.assertFalse(tail.completions)
        tail.receiver.join.assert_called_once()
        self.assertIn("feedback broken", str(future.exception()))
        self.assertTrue(caught.exception.exceptions)
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references),
                        "Failed completion retained outputs after their budget was returned")

    def test_failed_update_retains_storage_until_its_event_after_clearing_traceback(self):
        manager = RequestDataManager("cpu", gpu_bytes=256, cpu_bytes=256, pinned_bytes=256)
        lh, sh = DataHandle("failed", "latents"), DataHandle("failed", "static")
        manager.register_many({lh: {name: torch.ones(3, 2) for name in ("video", "audio")}, sh: {}})
        leases, reservation = manager.acquire_many({lh: 0, sh: 0}, output_bytes=48)
        done = threading.Event()
        event = SimpleNamespace(query=done.is_set, synchronize=done.set)

        class FailedSender:
            def submit(self, *args, **kwargs):
                raise OSError("feedback broken")

        tail = object.__new__(TailUpdates)
        tail.manager, tail.status_stream = manager, None
        # A rejected update must retain its unpublished output until GPU use ends.
        result = UpdateResult(torch.zeros(3, 2), torch.zeros(3, 2), torch.tensor(1))
        references = [weakref.ref(result.video), weakref.ref(result.audio)]
        worker = ThreadPoolExecutor(max_workers=1)
        try:
            future = worker.submit(tail._complete, ("failed", 0), (0, 1, 6), {"final": False},
                                   (*leases, reservation), result, event, {}, FailedSender(), None)
            del result
            with self.assertRaisesRegex(OSError, "feedback broken"):
                future.result(timeout=2)
            worker.shutdown(wait=True)
            gc.collect()
            self.assertIsInstance(future.exception().__context__, ValueError)
            self.assertIn("Non-finite update", str(future.exception().__context__))
            self.assertEqual(manager.used["device"], 96)
            self.assertTrue(all(reference() is not None for reference in references))
            done.set()
            manager.poll()
            gc.collect()
            self.assertEqual(manager.used, {"device": 0, "host": 0})
            self.assertTrue(all(reference() is None for reference in references))
        finally:
            done.set()
            worker.shutdown(wait=True)
            manager.close()
