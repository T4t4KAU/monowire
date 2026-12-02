"""Bounded, completion-driven request scheduling, without denoising-step barriers."""

import asyncio
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from .async_utils import await_completion
from .device_memory import DeviceMemoryLimits
from .interfaces import BatchExecutor, PipelineFailure, RequestAdapter
from .memory import MemoryLimits, storage_bytes


@dataclass(frozen=True)
class ContinuousConfig:
    max_active_requests: int | None = 32
    microbatch_size: int = 8
    downstream_batch_size: int = 8
    async_transport: bool = field(default=True, kw_only=True)
    prefix_buffer_batches: int = field(default=2, kw_only=True)
    memory_limits: MemoryLimits | DeviceMemoryLimits | None = field(default=None, kw_only=True)
    host_pending_limit: int | None = field(default=128, kw_only=True)
    queue_policy: str | None = field(default=None, kw_only=True)
    # Zero preserves the original dispatch order. Positive widths are calibrated
    # stage milliseconds for physical B1.
    cost_bucket_ms: int = field(default=0, kw_only=True)
    update_location: str = field(default="ingress", kw_only=True)
    update_kernel: str = field(default="reference", kw_only=True)
    state_gpu_bytes: int | None = field(default=None, kw_only=True)
    state_cpu_bytes: int | None = field(default=None, kw_only=True)
    state_pinned_bytes: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        # Omitted policy is count unless a legacy caller explicitly supplied
        # memory_limits. Materialize the choice in configs and manifests.
        if self.queue_policy is None:
            object.__setattr__(self, "queue_policy", self.resolved_queue_policy)
        if type(self.cost_bucket_ms) is not int or self.cost_bucket_ms < 0:
            raise ValueError("cost_bucket_ms must be a nonnegative integer")
        if self.cost_bucket_ms and (self.microbatch_size, self.downstream_batch_size) != (1, 1):
            raise ValueError("Cost-bucket dispatch is calibrated for physical B1")
        if self.update_location not in {"ingress", "tail"}:
            raise ValueError("update_location must be ingress or tail")
        if self.update_kernel not in {"reference", "fused"}:
            raise ValueError("update_kernel must be reference or fused")
        if self.update_location == "ingress" and self.update_kernel != "reference":
            raise ValueError("Fused updates currently require update_location=tail")
        if self.update_location == "tail":
            for name in ("state_gpu_bytes", "state_cpu_bytes", "state_pinned_bytes"):
                if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                    raise ValueError(f"Tail update requires an explicit positive {name}")
            if self.microbatch_size != 1 or self.downstream_batch_size != 1:
                raise ValueError("Initial tail update requires physical BS1")
        # Keep the historical count path as the default. Explicit policies
        # select the existing implementations, without changing transport mode.
        if self.queue_policy not in ("auto", "count", "bytes", "ring", "pool"):
            raise ValueError("queue_policy must be auto, count, bytes, ring, or pool")
        if self.queue_policy in ("ring", "pool") and self.memory_limits is None:
            object.__setattr__(
                self,
                "memory_limits",
                DeviceMemoryLimits(workspace_bytes=3 * 1024**3, buffer_strategy=self.queue_policy),
            )
        if self.queue_policy != "auto" and self.queue_policy != self.resolved_queue_policy:
            raise ValueError("queue_policy conflicts with memory_limits")
        if type(self.async_transport) is not bool:
            raise ValueError("async_transport must be a boolean")
        sizes = (
            self.microbatch_size,
            self.downstream_batch_size,
            self.prefix_buffer_batches,
        )
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Request capacity and batch size must be positive")
        if self.host_pending_limit is not None and (
            type(self.host_pending_limit) is not int or self.host_pending_limit < 1
        ):
            raise ValueError("Host pending limit must be positive or None")
        if self.memory_limits is not None and not isinstance(
            self.memory_limits, (MemoryLimits, DeviceMemoryLimits)
        ):
            raise ValueError("memory_limits must be a MemoryLimits or DeviceMemoryLimits instance")
        if self.max_active_requests is None:
            if self.memory_limits is None:
                raise ValueError("Unlimited active count requires a request byte budget")
        elif type(self.max_active_requests) is not int or self.max_active_requests < 1:
            raise ValueError("Active request capacity must be positive or None")
        if self.max_active_requests is not None and self.microbatch_size > self.max_active_requests:
            raise ValueError("Batch size exceeds active request capacity")
        if self.memory_limits is not None and (
            self.microbatch_size != 1 or self.downstream_batch_size != 1
        ):
            raise ValueError("Byte residency currently supports BS1 only")

    @property
    def resolved_queue_policy(self):
        """Report the effective policy, including legacy memory_limits callers."""
        if isinstance(self.memory_limits, DeviceMemoryLimits):
            return self.memory_limits.buffer_strategy
        if isinstance(self.memory_limits, MemoryLimits):
            return "bytes"
        return "count"


@dataclass
class PreparedStep:
    request_id: str
    step: int
    hit: bool
    compatibility: Any
    payload: Any
    memory_lease: Any = field(default=None, repr=False)
    prefix_batch: Any = field(default=None, repr=False)


@dataclass
class _Request:
    key: str
    value: Any
    future: asyncio.Future
    state: Any = None
    inflight: bool = False
    reserved_bytes: int = 0
    memory_lease: Any = None
    admission_kwargs: dict = field(default_factory=dict)
    estimated_bytes: int | None = None
    estimating: bool = False


class ContinuousScheduler:
    """DiT methods run on the owner thread; codec methods are asynchronous.

    adapter: admit(key, value), prepare(state), prepare_batch(prepared),
    commit(state, prepared, output),
    finished(state), finish(state), release(state).
    executor: submit(list[PreparedStep]) -> list[Future[output]].
    Each request has at most one step in flight. Different requests need not
    have equal step indices. Cancellation drains in-flight work before cleanup.
    """

    def __init__(
        self,
        adapter: RequestAdapter,
        executor: BatchExecutor,
        config=None,
        on_event=None,
        *,
        retire_on_final_dispatch=False,
    ):
        self.adapter, self.executor = adapter, executor
        self.retire_on_final_dispatch = retire_on_final_dispatch
        self.forward_sealed = False
        self.config = config or ContinuousConfig()
        self.on_event = on_event or (lambda event: None)
        self.pending = OrderedDict()  # Submitted requests awaiting an active slot.
        self.active = {}  # Includes encoding, denoising and decoding.
        self.ingress = OrderedDict()  # Compatible steps awaiting prefix computation.
        self.ready = {}  # Steps grouped by cache route after prefix computation.
        self.cost_sequence = 0
        if self.config.cost_bucket_ms and not callable(getattr(adapter, "estimate_stage_ms", None)):
            raise ValueError("Cost-bucket dispatch requires an adapter stage cost estimate")
        self.tasks = {}  # Dispatched DiT steps, one per request at most.
        self.io_tasks = {}  # Asynchronous admission and output decoding.
        self.ids = set()
        self.wakeup = asyncio.Event()
        self.closing = False
        self.task = None
        self.failure_signal = None
        self._executor_failure = None
        self.resident_bytes = 0
        self.peak_resident_bytes = 0
        self.memory_pool = getattr(adapter, "memory_pool", None)
        if isinstance(self.config.memory_limits, DeviceMemoryLimits) and self.memory_pool is None:
            raise ValueError("Dynamic admission requires a shared device memory pool")

    def start(self):
        """Monitor the executor while waiting for the first or next arrival."""
        if self.closing:
            raise RuntimeError("Scheduler is closing")
        if self.task is None:
            self._executor_failure = self.executor.start(on_capacity=self.wakeup.set)
            self._executor_failure.add_done_callback(self._wake)
            self.failure_signal = asyncio.get_running_loop().create_future()
            self.task = asyncio.create_task(self._run())
        return self.task

    def _wake(self, _):
        self.wakeup.set()

    def _request_done(self, request):
        # A queued request owns no in-flight state. Release it before the
        # engine consumes cancellation and returns its submission credit.
        if request.future.cancelled() and self.pending.get(request.key) is request:
            if not request.estimating:
                del self.pending[request.key]
                self._release(request)
        elif request.future.cancelled() and getattr(self.adapter, "cancellable_admission", False):
            for task, (owner, phase) in self.io_tasks.items():
                if owner is request and phase == "admit":
                    task.cancel()
        self.wakeup.set()

    def _event(self, name, **values):
        try:
            self.on_event({"event": name, "time": time.monotonic(), **values})
        except Exception:
            logging.getLogger("monowire").exception("Continuous event observer failed")

    def submit(self, request_id, value):
        if self.closing:
            raise RuntimeError("Scheduler is closing")
        if request_id in self.ids:
            raise ValueError(f"Duplicate request ID: {request_id}")
        self.start()
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        dependencies = getattr(self.adapter, "admission_dependencies", None)
        request = _Request(request_id, value, future,
                           admission_kwargs=dependencies(value) if dependencies else {})
        self.ids.add(request_id)
        self.pending[request_id] = request
        future.add_done_callback(lambda _: self._request_done(request))
        self.wakeup.set()
        return future

    def cancel(self, request_id):
        request = self.active.get(request_id)
        if request is None:
            request = self.pending.get(request_id)
        return request.future.cancel() if request is not None else False

    async def close(self):
        self.closing = True
        self.wakeup.set()
        if self.task is not None:
            await await_completion(self.task)

    def _release(self, request, error=None, result=None):
        try:
            if request.state is not None:
                self.adapter.release(request.state)
        except Exception as exc:
            error = error or exc
        if getattr(request, "memory_lease", None) is not None:
            lease = request.memory_lease
            request.memory_lease = None
            try:
                release = getattr(self.adapter, "release_memory_lease", None)
                if release is None:
                    self.memory_pool.release_after_compute(lease)
                else:
                    release(request.key, lease)
            except Exception as exc:
                error = error or exc
        self.active.pop(request.key, None)
        self.resident_bytes -= request.reserved_bytes
        request.reserved_bytes = 0
        self.ids.discard(request.key)
        if not request.future.done():
            if error is None:
                request.future.set_result(result)
            else:
                request.future.set_exception(error)
        self._event("released", request_id=request.key, error=str(error) if error else None)

    def _prepare(self, request):
        if request.future.cancelled():
            self._release(request)
            return
        prepared = self.adapter.prepare(request.state)
        prepared.memory_lease = getattr(request, "memory_lease", None)
        if isinstance(self.config.memory_limits, MemoryLimits):
            estimate = self.adapter.estimate_step_bytes(request.state)
            if estimate > self.config.memory_limits.buffer_bytes:
                raise ValueError(f"Step needs {estimate} bytes; exceeds prefix budget")
        if prepared.request_id != request.key:
            raise RuntimeError("Adapter returned the wrong request identity")
        key = prepared.compatibility
        if self.config.cost_bucket_ms:
            cost_ms = self.adapter.estimate_stage_ms(request.state)
            band = int(cost_ms // self.config.cost_bucket_ms)
            # Prefer expensive bands within each arrival window. New windows
            # cannot indefinitely overtake cheaper steps in older windows.
            window = self.cost_sequence // (self.config.max_active_requests or 32)
            self.cost_sequence += 1
            key = (window, -band, key)
        bucket = self.ingress.setdefault(key, deque())
        bucket.append((request, prepared))
        self._event("prefix_ready", request_id=request.key, step=prepared.step)

    def _can_prepare(self):
        # Cancellation retires its claim even if the dependency can never become
        # ready. Do not put cleanup behind the prefetch/capacity gate.
        for compatibility, bucket in list(self.ingress.items()):
            kept = deque()
            for request, prepared in bucket:
                if request.future.cancelled():
                    self._release(request)
                else:
                    kept.append((request, prepared))
            if kept:
                self.ingress[compatibility] = kept
            else:
                del self.ingress[compatibility]
        ready = getattr(self.adapter, "ready_to_prepare", None)
        if ready is not None and not any(ready(prepared) for bucket in self.ingress.values()
                                         for _, prepared in bucket):
            return False
        limits = self.config.memory_limits
        if self.memory_pool is not None:
            # No queue partition: already admitted request state covers preparation.
            return bool(self.ingress)
        if limits is not None:
            ready_bytes = sum(
                storage_bytes(p.payload) for bucket in self.ready.values() for _, p in bucket
            )
            return any(
                ready_bytes + self.adapter.estimate_step_bytes(bucket[0][0].state)
                <= limits.buffer_bytes
                for bucket in self.ingress.values()
                if bucket
            )
        # Keep a batch's credit until its last queued member leaves ready.
        # A workload ceiling can produce batches much smaller than the count cap.
        queued_batches = {
            id(p.prefix_batch) if p.prefix_batch is not None else id(p)
            for bucket in self.ready.values()
            for _, p in bucket
        }
        return len(queued_batches) < self.config.prefix_buffer_batches

    def _prepare_batch(self):
        """Run one ingress batch, then let dispatched work advance before the next."""
        if not self._can_prepare():
            return
        if self.config.cost_bucket_ms:
            # Stable within a band. The loop below can bypass an entire band
            # whose dependencies or byte reservations are not ready.
            self.ingress = OrderedDict(sorted(self.ingress.items(), key=lambda pair: pair[0][:2]))
        for _ in range(len(self.ingress)):
            compatibility, bucket = self.ingress.popitem(last=False)
            if isinstance(self.config.memory_limits, MemoryLimits):
                ready_bytes = sum(
                    storage_bytes(p.payload) for group in self.ready.values() for _, p in group
                )
                estimate = self.adapter.estimate_step_bytes(bucket[0][0].state)
                if ready_bytes + estimate > self.config.memory_limits.buffer_bytes:
                    self.ingress[compatibility] = bucket
                    # _can_prepare found an admissible bucket; rotate until it.
                    continue
            members = self._take_batch(bucket)
            if bucket:
                # Round-robin compatible groups, keeping FIFO order within
                # each group. A busy group cannot starve another shape/task.
                self.ingress[compatibility] = bucket
            if not members:
                continue
            try:
                expected = [(request.key, prepared.step) for request, prepared in members]
                outputs = self.adapter.prepare_batch([prepared for _, prepared in members])
                if isinstance(self.config.memory_limits, MemoryLimits):
                    actual = sum(storage_bytes(p.payload) for p in outputs)
                    if actual > estimate:
                        raise PipelineFailure(
                            f"Prefix footprint {actual} exceeds reservation {estimate}"
                        )
                if [(prepared.request_id, prepared.step) for prepared in outputs] != expected:
                    raise RuntimeError("Ingress batch changed request identities or order")
                self._event("prefix_dispatched", requests=expected)
                prefix_batch = object()
                for (request, _), prepared in zip(members, outputs, strict=True):
                    prepared.prefix_batch = prefix_batch
                    prepared.memory_lease = getattr(request, "memory_lease", None)
                    if getattr(request, "memory_lease", None) is not None:
                        request.memory_lease.update(prepared.payload)
                    route = (prepared.hit, prepared.compatibility)
                    if self.config.cost_bucket_ms:
                        # Preserve the selected order even across cache routes
                        # and compatibility groups while the sender is full.
                        route += (prefix_batch,)
                    ready = self.ready.setdefault(route, deque())
                    ready.append((request, prepared))
                    self._event(
                        "ready", request_id=request.key, step=prepared.step, hit=prepared.hit
                    )
            except PipelineFailure:
                raise
            except Exception as exc:
                for request, _ in members:
                    self._release(request, exc)
            return

    def _take_batch(self, bucket):
        """Take a FIFO batch, releasing canceled requests without consuming a slot."""
        members = []
        candidates = len(bucket)
        while bucket and len(members) < self.config.microbatch_size and candidates:
            candidates -= 1
            request, prepared = bucket[0]
            ready = getattr(self.adapter, "ready_to_prepare", None)
            if not request.future.cancelled() and ready is not None and not ready(prepared):
                bucket.rotate(-1)
                continue
            accepts = getattr(self.adapter, "accepts_batch", None)
            if (
                not request.future.cancelled()
                and members
                and accepts is not None
                and not accepts([p for _, p in members], prepared)
            ):
                break
            bucket.popleft()
            if request.future.cancelled():
                self._release(request)
            else:
                members.append((request, prepared))
        return members

    def _start_io(self, request, phase, operation):
        task = asyncio.create_task(operation)
        self.io_tasks[task] = (request, phase)
        task.add_done_callback(self._wake)

    def _admit(self):
        while self.pending and (
            self.config.max_active_requests is None
            or len(self.active) < self.config.max_active_requests
        ):
            key, candidate = next(iter(self.pending.items()))
            if candidate.estimating:
                break
            if candidate.future.cancelled():
                del self.pending[key]
                self._release(candidate)
                continue
            reserved = 0
            if self.config.memory_limits is not None:
                try:
                    reserved = candidate.estimated_bytes
                    if reserved is None:
                        estimate = getattr(self.adapter, "estimate_request_bytes_async", None)
                        if estimate is not None:
                            self._start_io(candidate, "estimate",
                                           estimate(candidate.value, **candidate.admission_kwargs))
                            candidate.estimating = True
                            break
                        reserved = self.adapter.estimate_request_bytes(candidate.value)
                        candidate.estimated_bytes = reserved
                    if type(reserved) is not int or reserved < 1:
                        raise ValueError("Adapter must reserve a positive request byte count")
                    if (
                        isinstance(self.config.memory_limits, MemoryLimits)
                        and reserved > self.config.memory_limits.request_bytes
                    ):
                        raise ValueError(f"Request needs {reserved} bytes; exceeds request budget")
                except Exception as error:
                    del self.pending[key]
                    self._release(candidate, error)
                    continue
                if self.memory_pool is not None:
                    try:
                        candidate.memory_lease = self.memory_pool.try_reserve(reserved)
                    except ValueError as error:
                        del self.pending[key]
                        self._release(candidate, error)
                        continue
                    if candidate.memory_lease is None:
                        self._event(
                            "memory_backpressure",
                            requested_bytes=reserved,
                            **self.memory_pool.snapshot(),
                        )
                        break
                elif self.resident_bytes + reserved > self.config.memory_limits.request_bytes:
                    self._event(
                        "memory_backpressure",
                        requested_bytes=reserved,
                        resident_bytes=self.resident_bytes,
                    )
                    break
            _, request = self.pending.popitem(last=False)
            # Reserve the slot before asynchronous encoding starts. Admission,
            # denoising and decoding all count toward bounded residency.
            self.active[request.key] = request
            request.reserved_bytes = reserved
            self.resident_bytes += reserved
            self.peak_resident_bytes = max(self.peak_resident_bytes, self.resident_bytes)
            self._start_io(request, "admit", self.adapter.admit(request.key, request.value, **request.admission_kwargs))

    def _complete_io(self):
        for task in [task for task in self.io_tasks if task.done()][: self.config.microbatch_size]:
            request, phase = self.io_tasks.pop(task)
            if phase == "estimate":
                request.estimating = False
                try:
                    size = task.result()
                    if type(size) is not int or size < 1:
                        raise ValueError("Adapter must reserve a positive request byte count")
                    request.estimated_bytes = size
                except (Exception, asyncio.CancelledError) as error:
                    del self.pending[request.key]
                    self._release(request, error)
                continue
            try:
                result = task.result()
                if phase == "admit":
                    request.state = result
                    if getattr(request, "memory_lease", None) is not None:
                        request.memory_lease.update(self.adapter.resident_payload(result))
                    if self.config.memory_limits is not None:
                        self.adapter.validate_request_reservation(result, request.reserved_bytes)
                    self._event("admitted", request_id=request.key)
                    self._prepare(request)
                else:
                    self._release(request, result=result)
            except asyncio.CancelledError:
                if not request.future.cancelled():
                    raise
                self._release(request)
            except Exception as exc:
                self._release(request, exc)

    def _dispatch(self):
        for key, bucket in list(self.ready.items()):
            while bucket:
                if not key[0] and not self.executor.can_submit:
                    break
                members = self._take_batch(bucket)
                if not members:
                    continue
                try:
                    if (
                        (self.config.memory_limits is not None or self.config.update_location == "tail")
                        and not self.executor.can_submit_prepared([p for _, p in members])
                    ):
                        bucket.extendleft(reversed(members))
                        break
                    outputs = self.executor.submit([prepared for _, prepared in members])
                    if len(outputs) != len(members):
                        raise RuntimeError("Executor future count does not match batch")
                except PipelineFailure:
                    raise
                except Exception as exc:
                    for request, _ in members:
                        self._release(request, exc)
                else:
                    for (request, prepared), future in zip(members, outputs, strict=True):
                        if request.inflight:
                            raise RuntimeError("Two steps of the same request are in flight")
                        request.inflight = True
                        self.tasks[future] = (request, prepared)
                        future.add_done_callback(self._wake)
                        validate = getattr(self.adapter, "validate_inflight_reservation", None)
                        if self.config.memory_limits is not None and validate is not None:
                            try:
                                validate(request.state, prepared, request.reserved_bytes)
                            except Exception as error:
                                raise PipelineFailure(str(error)) from error
                    self._event(
                        "dispatched",
                        requests=[(prepared.request_id, prepared.step) for _, prepared in members],
                        hit=key[0],
                    )
            if not bucket:
                self.ready.pop(key, None)

    def _complete(self):
        for future in [future for future in self.tasks if future.done()][
            : self.config.microbatch_size
        ]:
            request, prepared = self.tasks.pop(future)
            request.inflight = False
            try:
                output = future.result()
                if request.future.cancelled():
                    self._release(request)
                    continue
                self.adapter.commit(request.state, prepared, output)
                if isinstance(output, dict) and output.get("kind") == "tail_update":
                    self._event("tail_update_completed", request_id=request.key,
                                step=prepared.step, **output.get("metrics", {}))
                if getattr(request, "memory_lease", None) is not None:
                    request.memory_lease.update(self.adapter.resident_payload(request.state))
                if self.config.memory_limits is not None:
                    self.adapter.validate_request_reservation(request.state, request.reserved_bytes)
                self._event("step_completed", request_id=request.key, step=prepared.step)
                if self.adapter.finished(request.state):
                    self._start_io(request, "finish", self.adapter.finish(request.state))
                else:
                    self._prepare(request)
            except PipelineFailure:
                raise
            except Exception as exc:
                self._release(request, exc)

    def _has_work(self):
        return bool(self.pending or self.active or self.tasks or self.io_tasks)

    def _can_dispatch(self):
        if self.config.memory_limits is None and self.config.update_location != "tail":
            return bool(self.ready) and self.executor.can_submit
        return any(
            bucket and self.executor.can_submit_prepared([bucket[0][1]])
            for bucket in self.ready.values()
        )

    async def _seal_final_dispatch(self):
        if not self.retire_on_final_dispatch or self.forward_sealed or not self.closing:
            return
        # Source exhaustion alone is insufficient: pending admissions and every
        # earlier-step feedback may still create more forward work.
        if self.pending or self.ingress or self.ready:
            return
        if any(phase == "admit" for _, phase in self.io_tasks.values()):
            return
        is_final = getattr(self.adapter, "is_final_step", None)
        seal = getattr(self.executor, "seal", None)
        if is_final is None or seal is None:
            return
        if any(not is_final(request.state, prepared) for request, prepared in self.tasks.values()):
            return
        await seal()
        self.forward_sealed = True
        self._event("forward_sealed")

    async def _run(self):
        try:
            while not self.closing or self._has_work():
                self.wakeup.clear()
                if self._executor_failure.done():
                    raise self._executor_failure.result()
                poll = getattr(self.adapter, "poll", None)
                if poll is not None:
                    poll()
                self._complete_io()
                self._complete()
                self._admit()
                self._dispatch()
                self._prepare_batch()
                self._dispatch()
                await self._seal_final_dispatch()
                if self.closing and not self._has_work():
                    break
                if (
                    (self.ingress and self._can_prepare())
                    or self._can_dispatch()
                    or any(task.done() for task in (*self.tasks, *self.io_tasks))
                ):
                    await asyncio.sleep(0)
                else:
                    if self.memory_pool is None and not getattr(self.adapter, "async_preparation", False):
                        await self.wakeup.wait()
                    else:
                        # CUDA completion/external releases need not emit a scheduler event.
                        try:
                            await asyncio.wait_for(self.wakeup.wait(), 0.01)
                        except TimeoutError:
                            pass
        except BaseException as error:
            await self._drain_failed(error)
            raise
        finally:
            self._executor_failure.remove_done_callback(self._wake)

    async def _drain_failed(self, error):
        self.closing = True
        # Notify the owner before draining: its source finalizer may release
        # resources needed by outstanding I/O. Task completion is too late.
        self.failure_signal.set_result(error)
        abort = getattr(self.adapter, "abort_waiters", None)
        if abort is not None:
            abort(error)
        # Cancellation cannot stop CUDA work or a worker thread. Drain before
        # releasing storage, including admissions completed during shutdown.
        try:
            await await_completion(
                asyncio.gather(*self.tasks, *self.io_tasks, return_exceptions=True)
            )
        finally:
            for task, (request, phase) in self.io_tasks.items():
                if phase == "admit" and not task.cancelled() and task.exception() is None:
                    request.state = task.result()
            for request in [*self.active.values(), *self.pending.values()]:
                self._release(request, RuntimeError(f"Continuous scheduler failed: {error}"))
            self.pending.clear()
            self.ingress.clear()
            self.ready.clear()
            self.tasks.clear()
            self.io_tasks.clear()
