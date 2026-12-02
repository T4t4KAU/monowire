"""Request-local state channel and background completion for tail Euler updates."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from ...buffers import retire_message
from ...channels import (
    HEARTBEAT_INTERVAL,
    SHUTDOWN_TIMEOUT,
    BufferedSender,
    _clear_exception_frames,
    _spec_bytes,
    create_channels,
    ready_event,
    record_stream,
)
from ...memory import storage_bytes
from ...residency import DataHandle, RequestDataManager
from .update import check_status, update_latents


def make_manager(device, config, *, pool=None):
    return RequestDataManager(
        device,
        gpu_bytes=config.state_gpu_bytes,
        cpu_bytes=config.state_cpu_bytes,
        pinned_bytes=config.state_pinned_bytes,
        pool=pool,
    )


def create_state_channels(topology, device, config, *, pool=None, replicas=1):
    # Separate communicators even for PP2, whose ordinary forward edge is also 0->1.
    side = SimpleNamespace(
        world_size=topology.world_size,
        edges=[(0, topology.world_size - 1)],
        ingress_replicas=1,
        buffer_size=topology.buffer_size,
        # A packet fits one state budget; send accounting includes a possible
        # contiguous wire copy as well as its source tensors.
        buffer_bytes=2 * config.state_gpu_bytes,
    )
    channels = create_channels(side, device, async_transport=True, replicas=replicas)
    for channel in channels.values():
        channel.wire_memory_pool = pool
        channel.admission_protocol = True
    return channels


class StateReception:
    """Capacity acquired from metadata, before TensorChannel allocates a payload."""

    def __init__(self, manager, reservation):
        self.manager, self.reservation = manager, reservation

    def close(self, *, value=None, ready=None):
        self.manager.discard_output(self.reservation, value=value, ready=ready)


class TailIngress:
    def __init__(self, channel, config, device):
        self.channel, self.config, self.device = channel, config, device
        self.sender = None
        self.manager = make_manager(device, config)

    def start(self, on_error, on_capacity):
        if self.sender is None:
            self.sender = BufferedSender(
                self.channel, 2, on_error=on_error, on_capacity=on_capacity
            )

    def can_send(self, prepared=None):
        if self.sender is None:
            return False
        self.sender.check()
        if prepared is None:
            return not self.sender.queue.full()
        payload = prepared[0].payload["tail_state"]
        if storage_bytes(payload) > self.config.state_gpu_bytes:
            raise ValueError("State packet exceeds the receive working-set budget")
        if "initial" in payload:
            # Usually reserved before native latent construction. Also enforce
            # it at this boundary for callers supplying prepared state directly.
            backing = payload.setdefault("backing_bytes", (
                2 * storage_bytes(payload["initial"]) + storage_bytes(payload["static"])
                + 2 * storage_bytes(payload["context"])))
            if not self.manager.reserve_request(payload["key"], backing):
                return False
        return self.sender.queue.can_put((payload, None))

    def submit_prepared(self, step, ticket):
        payload = step.payload
        # State is independent of the local DiT blocks. Prepared native steps
        # carry the producer event, direct callers provide ready inputs here.
        event = payload.pop("state_ready") if "state_ready" in payload else ready_event(self.device)
        message = payload.pop("tail_state")
        leases = payload.pop("data_leases")
        try:
            self.sender.submit_nowait(
                {**message, "ticket": ticket},
                event,
                on_sent=lambda done: [self.manager.release(lease, event=done) for lease in leases],
            )
            if "state" in payload:
                payload["state"].extra.pop("monowire_data_leases", None)
        except BaseException:
            for lease in leases:
                if not lease.closed:
                    self.manager.release(lease, event=event)
            raise

    def retire(self, key):
        # Control-only messages take zero bytes, including when the data queue is full.
        try:
            if self.sender is not None:
                self.sender.submit_nowait({"retire": key})
        finally:
            self.manager.retire_request(key)

    def close(self):
        errors = []
        for operation in (self.close_sender, self.manager.close):
            try:
                operation()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Ingress state cleanup failed", errors)

    def close_sender(self):
        if self.sender is not None:
            try:
                self.sender.close()
            finally:
                self.sender = None


class TailUpdates:
    """Only project() executes model code, on the existing stage actor thread."""

    def __init__(self, transformer, channel, config, *, pool=None, start_receiver=True):
        self.transformer, self.channel, self.config = transformer, channel, config
        self.device = transformer.pp_group.device
        self.manager = make_manager(self.device, config, pool=pool)
        self.contexts = {}
        self.errors = {}
        self.expected = {}
        self.lock = threading.RLock()
        self.failure = None
        self.stopped = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tail-completion")
        self.completions = set()
        self.ready_leases = {}
        self.context_bytes = 0
        self.context_peak = 0
        self.update_count = 0
        self.status_stream = (
            torch.cuda.Stream(device=self.device)
            if torch.device(self.device).type == "cuda"
            else None
        )
        self.closing = threading.Event()
        self.channel.receive_admission = self._admit_receive
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        if start_receiver:
            self.receiver.start()

    def _admit_receive(self, spec):
        fields = dict(spec[1])
        size = _spec_bytes(spec, self.channel.dictionary)
        if "stop" in fields or "retire" in fields:
            return None
        key = fields["key"][1]
        context_size = sum(_spec_bytes(fields[name], self.channel.dictionary)
                           for name in ("context", "adaln_key", "schedule", "ticket", "final"))
        if "initial" in fields:
            latent_size = _spec_bytes(fields["initial"], self.channel.dictionary)
            static_size = _spec_bytes(fields["static"], self.channel.dictionary)
        else:
            latent_size = self.manager.size(DataHandle(key, "latents"))
            static_size = self.manager.size(DataHandle(key, "static"))
        if 2 * latent_size + static_size + context_size > self.manager.limits["device"]:
            raise ValueError("Tail state, context and output exceed the device working-set budget")
        if max(latent_size, static_size, context_size) > min(
                self.manager.limits["host"], self.manager.pinned_limit):
            raise ValueError("Tail dependencies exceed host or pinned staging capacity")
        # No payload tensor exists while this receive worker waits. Actor-side
        # computation and eviction of other requests can continue independently.
        next_heartbeat = time.monotonic() + HEARTBEAT_INTERVAL
        backing = None
        if "initial" in fields:
            backing = fields["backing_bytes"][1]
            if backing < 2 * latent_size + static_size + 2 * context_size:
                raise ValueError("Tail request backing does not cover versions and step contexts")
        while True:
            if self.closing.is_set():
                raise TimeoutError("Tail receive admission stopped before allocation")
            admitted = backing is None or self.manager.reserve_request(key, backing)
            if admitted:
                reservation = self.manager.reserve_output(size, request_id=key)
                if reservation is not None:
                    break
            if time.monotonic() >= next_heartbeat:
                self.channel.admission_pending()
                next_heartbeat = time.monotonic() + HEARTBEAT_INTERVAL
            self.closing.wait(0.001)
        return StateReception(self.manager, reservation)

    def _receive(self):
        try:
            if torch.device(self.device).type == "cuda":
                torch.cuda.set_device(self.device)
            while True:
                if self._receive_one(self.channel.recv()):
                    return
        except BaseException as error:
            _clear_exception_frames(error)
            self.failure = error

    def _receive_one(self, received):
        try:
            self._install_received(received)
            return self.stopped
        finally:
            try:
                if received.admission is not None:
                    received.admission.close(value=received.value, ready=received.ready)
            finally:
                retire_message(received.value, received.ready)

    def _install_received(self, received):
        message = received.value
        if received.ready is not None:
            received.ready.synchronize()
        self.channel.inflight.reap()
        if message.get("stop"):
            self.stopped = True
            return
        if "retire" in message:
            key = message["retire"]
            self.manager.retire_request(key)
            with self.lock:
                self.expected.pop(key, None)
                for identity in [i for i in self.contexts if i[0] == key]:
                    _, size = self.contexts.pop(identity)
                    self.context_bytes -= size
                self.errors.pop(key, None)
            return
        key, step = message["key"], message["step"]
        try:
            values = {}
            if "initial" in message:
                values.update({DataHandle(key, "latents"): message["initial"],
                               DataHandle(key, "static"): message["static"]})
                with self.lock:
                    if key in self.expected:
                        raise ValueError("Duplicate tail request")
                    self.expected[key] = 0
            context = {
                name: message[name]
                for name in ("context", "adaln_key", "schedule", "ticket", "final")
            }
            context["context_refs"] = message.get("context_refs", ())
            size = storage_bytes(context)
            handle = DataHandle(key, f"context:{step}")
            values[handle] = context
            with self.lock:
                if self.expected.get(key) != step or (key, step) in self.contexts:
                    raise ValueError("Stale or duplicate tail step")
                self.manager.register_many(values, reservation=received.admission.reservation)
                self.context_bytes += size
                self.context_peak = max(self.context_peak, self.context_bytes)
                self.contexts[key, step] = (handle, size)
        except Exception as error:
            with self.lock:
                self.errors[key] = str(error)

    def ready(self, identity):
        key, step = identity
        if self.failure is not None:
            raise RuntimeError("Tail state receiver failed") from self.failure
        with self.lock:
            if key in self.errors:
                return True
            if identity not in self.contexts:
                return False
        if identity in self.ready_leases:
            return True
        handles = {DataHandle(key, "latents"): step, DataHandle(key, "static"): 0,
                   DataHandle(key, f"context:{step}"): 0}
        acquired = self.manager.acquire_many(handles, output_bytes=self.manager.size(next(iter(handles))))
        if acquired is None:
            return False
        leases, reservation = acquired
        self.ready_leases[identity] = (*leases[:2], reservation, leases[2])
        return True

    def project(self, envelope, sender):
        identity = tuple(envelope["state_routes"][0])
        key, step = identity
        route = envelope["routes"][0]
        context = None
        leases = self.ready_leases.pop(identity, None)
        try:
            with self.lock:
                error = envelope.get("error") or self.errors.pop(key, None)
                context_info = self.contexts.pop(identity, None)
                if context_info is not None:
                    self.context_bytes -= context_info[1]
                context = leases[3].value if leases is not None else None
            if error:
                raise RuntimeError(error)
            if context is None or leases is None:
                raise RuntimeError("Tail update dispatched before state became ready")
            if context["ticket"] != route[1]:
                raise ValueError("Tail state/hidden ticket mismatch")
            record_stream(context)
            record_stream(envelope["payload"])
            transformer = self.transformer
            projection = dict(context["context"])
            for name in context.get("context_refs", ()):
                if name == "t_emb":
                    projection[name] = envelope["payload"]["t_emb"]
                elif name in ("infer_out_pos", "audio_pos"):
                    projection[name] = leases[1].value["positions"][name]
                elif name == "update_mask":
                    projection[name] = leases[1].value["video"]["mask"]
                elif name == "update_audio_mask":
                    projection[name] = leases[1].value["audio"]["mask"]
                else:
                    raise ValueError(f"Unknown tail projection input {name}")
            if transformer.adaln_cache is not None:
                transformer.adaln_cache.prepare_from_key(
                    projection["t_emb"], context["adaln_key"]
                )
            timings = None
            if torch.device(self.device).type == "cuda":
                timings = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                timings[0].record()
            with torch.profiler.record_function("monowire/tail/output_projection"):
                video, audio = transformer.finish_transformer_forward(
                    envelope["payload"]["hidden"], **projection
                )
            if timings is not None:
                timings[1].record()
            with torch.profiler.record_function("monowire/tail/latent_update"):
                result = update_latents(
                    leases[0].value,
                    {"video": video, "audio": audio},
                    leases[1].value,
                    context["schedule"],
                    kernel=self.config.update_kernel,
                )
            if timings is not None:
                timings[2].record()
            event = ready_event(self.device)
            self.manager.release(leases[3], event=event)
            self.manager.retire(leases[3].handle)
            self._enqueue(
                self._complete,
                identity,
                route,
                {"final": context["final"]},
                leases,
                result,
                event,
                envelope,
                sender,
                timings,
            )
        except Exception as error:
            event = ready_event(self.device)
            if leases is not None:
                for lease in (*leases[:2], leases[3]):
                    if not lease.closed:
                        self.manager.release(lease, event=event)
                self.manager.discard_output(leases[2], ready=event)
            retire_message(envelope, event)
            self.manager.retire_request(key)
            sender.submit({"items": [{"ticket": route[1], "error": str(error)}]})

    def _enqueue(self, fn, *args):
        # The actor bounds submitted completions through can_accept().
        self.can_accept()
        self.completions.add(self.worker.submit(fn, *args))

    def can_accept(self):
        for future in list(self.completions):
            if future.done():
                future.result()
                self.completions.remove(future)
        return len(self.completions) < 2

    def _complete(self, *args):
        try:
            self._complete_update(*args)
        except BaseException as error:
            # Clear the exited completion/send frames before the Future stores
            # their exception. In-flight storage remains owned by the manager
            # and transport events, not by this traceback.
            _clear_exception_frames(error)
            raise
        finally:
            args = None

    def _complete_update(self, identity, route, context, leases, result, event, envelope, sender, timings):
        key, step = identity
        value = {"video": result.video, "audio": result.audio}
        published = False
        output_lease = None
        sent = False
        try:
            if self.status_stream is not None:
                torch.cuda.set_device(self.device)
                with torch.cuda.stream(self.status_stream):
                    self.status_stream.wait_event(event)
                    status = torch.empty((), dtype=torch.int32, device="cpu", pin_memory=True)
                    status.copy_(result.status, non_blocking=True)
                    self.status_stream.synchronize()
            else:
                status = result.status
            check_status(status)
            for lease in leases[:2]:
                self.manager.release(lease, event=event)
            with self.manager.lock:
                self.manager.publish(
                    leases[0].handle,
                    value,
                    previous_version=step,
                    version=step + 1,
                    ready=event,
                    reservation=leases[2],
                )
                published = True
                output_lease = self.manager.acquire(leases[0].handle, version=step + 1)
            with self.lock:
                self.expected[key] = step + 1
            # Protect the payload until the sender's transfer has actually completed.
            metrics = dict(residency=self.manager.snapshot(), context_peak_bytes=self.context_peak)
            if timings is not None:
                metrics.update(
                    projection_gpu_elapsed_ms=timings[0].elapsed_time(timings[1]),
                    update_gpu_elapsed_ms=timings[1].elapsed_time(timings[2]),
                )
            sender.submit(
                {
                    "items": [
                        {
                            "ticket": route[1],
                            "result": {
                                "kind": "tail_update",
                                "key": key,
                                "step": step,
                                "version": step + 1,
                                "metrics": metrics,
                                **value,
                            },
                            "error": None,
                        }
                    ]
                },
                event,
                on_sent=lambda done: self.manager.release(output_lease, event=done),
            )
            sent = True
            if context["final"]:
                self.manager.retire_request(key)
                with self.lock:
                    self.expected.pop(key, None)
            self.update_count += 1
        except Exception as error:
            if output_lease is not None and not sent and not output_lease.closed:
                self.manager.release(output_lease, event=event)
            for lease in leases[:2]:
                if not lease.closed:
                    self.manager.release(lease, event=event)
            if not published:
                self.manager.discard_output(leases[2], value=value, ready=event)
            self.manager.retire_request(key)
            sender.submit({"items": [{"ticket": route[1], "error": str(error)}]})
        finally:
            retire_message(envelope, event)

    def drain_completions(self):
        self.worker.shutdown(wait=True)
        errors = []
        for future in list(self.completions):
            self.completions.remove(future)
            try:
                future.result()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Tail completions failed", errors)

    def close(self):
        self.closing.set()
        errors = []

        def attempt(operation, *args):
            try:
                operation(*args)
            except Exception as error:
                errors.append(error)

        attempt(self.drain_completions)
        if self.receiver.ident is not None:
            self.receiver.join(timeout=SHUTDOWN_TIMEOUT)
        if self.receiver.is_alive():
            errors.append(TimeoutError("Tail state receiver did not stop"))
        for leases in self.ready_leases.values():
            for lease in (*leases[:2], leases[3]):
                if not lease.closed:
                    attempt(self.manager.release_on_current_stream, lease)
            attempt(self.manager.discard_output, leases[2])
        self.ready_leases.clear()
        for handle, _ in self.contexts.values():
            attempt(self.manager.retire, handle)
        self.contexts.clear()
        if not self.receiver.is_alive():
            attempt(self.manager.close)
        if errors:
            raise ExceptionGroup("Tail state cleanup failed", errors)
