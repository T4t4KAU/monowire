"""Versioned request storage. Compute threads never wait for a migration.

GPU allocations use the runtime's existing DeviceMemoryPool when supplied.
The host worker owns pinned staging and transfer waits; callers retry prefetch
after capacity/completion notifications. A lease pins an entire dependency set.
"""

import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial

import torch

from .channels import _clear_exception_frames, ready_event, record_stream
from .memory import storage_bytes


def map_tensors(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        mapped = {}
        for key, item in value.items():
            mapped[key] = map_tensors(item, fn)
        return mapped
    if isinstance(value, (tuple, list)):
        items = []
        for item in value:
            items.append(map_tensors(item, fn))
        return tuple(items) if isinstance(value, tuple) else items
    return value


def _copy_storage_view(tensor, *, fn, copies):
    storage = tensor.untyped_storage()
    key = (tensor.device, storage._cdata)
    if key not in copies:
        raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, 0, (storage.nbytes(),), (1,))
        copies[key] = fn(raw)
    copied = copies[key]
    if copied.untyped_storage()._cdata == storage._cdata:
        return tensor
    result = torch.empty(0, dtype=tensor.dtype, device=copied.device).set_(
        copied.untyped_storage(), tensor.storage_offset(), tensor.size(), tensor.stride())
    if tensor.is_conj():
        result = result.conj()
    if tensor.is_neg():
        result = result._neg_view()
    return result


def map_storages(value, fn):
    """Copy each backing storage once, preserving views and dtype aliases.

    The ledger charges storage_bytes(), not the sum of tensor numel(). Copying
    individual views would both lose aliasing and allocate unaccounted bytes.
    """
    # Keep the cache and partial containers in frame locals. After the transfer
    # drains, traceback.clear_frames() can release them even if the error is kept.
    return map_tensors(value, partial(_copy_storage_view, fn=fn, copies={}))


@dataclass(frozen=True)
class DataHandle:
    request_id: str
    name: str


@dataclass
class Replica:
    value: object
    size: int
    ready: object = None
    credit: object = None
    readers: int = 0
    uses: list = field(default_factory=list)
    request_id: str | None = None

    def idle(self):
        self.uses[:] = [event for event in self.uses if not event.query()]
        return not self.readers and not self.uses and (self.ready is None or self.ready.query())


@dataclass
class Record:
    version: int
    copies: dict
    pending: dict = field(default_factory=dict)
    retired: bool = False
    request_id: str | None = None


@dataclass
class DataLease:
    handle: DataHandle
    version: int
    location: str
    replica: Replica
    closed: bool = False

    @property
    def value(self):
        if self.closed:
            raise RuntimeError("Accessing a released data lease")
        return self.replica.value


@dataclass(eq=False)
class WriteReservation:
    size: int
    credit: object
    consumed: bool = False
    request_id: str | None = None
    inflight: bool = False


@dataclass(eq=False)
class StagingReservation:
    size: int
    request_id: str
    inflight: bool = False


class RequestDataManager:
    def __init__(self, device, *, gpu_bytes, cpu_bytes, pinned_bytes, pool=None, notify=None):
        if min(gpu_bytes, cpu_bytes, pinned_bytes) <= 0:
            raise ValueError("Residency budgets must be positive")
        self.device = torch.device(device)
        self.limits = {"device": gpu_bytes, "host": cpu_bytes}
        self.used = {"device": 0, "host": 0}
        self.peak = dict(self.used)
        self.pinned_limit = pinned_bytes
        self.pinned_used = self.pinned_peak = 0
        self.pool = pool
        # Carve this domain out before receive arenas size themselves from the
        # remaining shared pool. Individual records consume this same reservation.
        self.pool_credit = pool.try_reserve(gpu_bytes) if pool is not None else None
        if pool is not None and self.pool_credit is None:
            raise BufferError("Cannot reserve the request-state working set")
        self.writes = set()
        self.staging = set()
        self.backing = {}
        self.retiring = set()
        self.retirement_credits = {}
        self.failure = None
        self.prefetch_claim = None
        self.notify = notify or (lambda: None)
        self.records = OrderedDict()
        self.old_records = []
        self.garbage = []
        self.lock = threading.RLock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="request-state")
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.closed = False
        self.transferred_bytes = 0

    def check_active(self):
        if self.failure is not None:
            raise RuntimeError("Request storage is shutting down") from self.failure
        if self.closed:
            raise RuntimeError("Request data manager is closed")

    def abort_waiters(self, error):
        """Stop capacity waits, while issued copies and leases retain ownership."""
        with self.lock:
            self.failure = error
            self.prefetch_claim = None
        self.notify()

    def reserve_request(self, request_id, size):
        """Promise pageable backing before admitting either rank's GPU state.

        The promise covers live versions, update output and step contexts. It
        allocates no CPU tensor; actual copies still use the existing host ledger.
        Thus every idle device replica has somewhere to go under pressure.
        """
        with self.lock:
            self.check_active()
            self.poll()
            if request_id in self.backing:
                if request_id in self.retiring or self.backing[request_id] != size:
                    raise ValueError("Conflicting request backing reservation")
                return True
            if size <= 0 or size > self.limits["host"]:
                raise ValueError("CPU backing budget must fit one complete request including progress")
            if sum(self.backing.values()) + size > self.limits["host"]:
                return False
            self.backing[request_id] = size
            return True

    def _logical_bytes(self, request_id):
        records = [*self.records.values(), *self.old_records]
        return (
            sum(next(iter(record.copies.values())).size for record in records
                if record.request_id == request_id and record.copies)
            + sum(write.size for write in self.writes if write.request_id == request_id)
            + sum(replica.size for _, replica in self.garbage if replica.request_id == request_id)
        )

    def _backing_available(self, request_id, size):
        if request_id is None:
            return True  # Low-level unmanaged storage API.
        if request_id not in self.backing or request_id in self.retiring:
            raise ValueError("Request has no active backing reservation")
        if size > self.backing[request_id]:
            raise ValueError("Data exceeds request backing reservation")
        return self._logical_bytes(request_id) + size <= self.backing[request_id]

    def _claim_deficit(self):
        if self.prefetch_claim is None:
            return 0
        requirements, output_bytes = self.prefetch_claim
        return output_bytes + sum(
            self.size(handle) for handle in requirements
            if "device" not in self.records[handle].copies
            and "device" not in self.records[handle].pending
        )

    def _reserve(self, location, size, *, use_claim=False):
        if size > self.limits[location]:
            raise ValueError(f"State of {size} bytes exceeds {location} residency budget")
        promised = self._claim_deficit() if location == "device" and not use_claim else 0
        if self.used[location] + size + promised > self.limits[location]:
            return False, None
        credit = None
        self.used[location] += size
        self.peak[location] = max(self.peak[location], self.used[location])
        return True, credit

    def _drop(self, location, replica):
        self.used[location] -= replica.size
        if replica.credit is not None:
            replica.credit.close()
        replica.value = None

    def register(self, handle, value, *, version=0, location="device", ready=None):
        with self.lock:
            self.check_active()
            self.poll()
            if self.closed or handle in self.records:
                raise ValueError("Closed manager or duplicate data handle")
            size = storage_bytes(value)
            if handle.request_id in self.backing and not self._backing_available(handle.request_id, size):
                raise BufferError("Request backing capacity is exhausted")
            accepted, credit = self._reserve(location, size)
            if not accepted:
                self.reclaim(location)
                raise BufferError("Request state capacity is exhausted")
            self.records[handle] = Record(version, {location: Replica(value, size, ready, credit)},
                                          request_id=handle.request_id)
        return handle

    def register_many(self, values, *, ready=None, reservation=None):
        """Atomically admit all initial dependencies or none; no partial pinning."""
        with self.lock:
            self.check_active()
            self.poll()
            if self.closed or any(handle in self.records for handle in values):
                raise ValueError("Closed manager or duplicate data handle")
            if reservation is not None:
                sizes = {handle: storage_bytes(value) for handle, value in values.items()}
                total = sum(sizes.values())
                if (reservation not in self.writes or reservation.consumed or reservation.inflight
                        or total > reservation.size):
                    raise ValueError("Initial data exceeds its preallocation reservation")
                if reservation.request_id is not None and any(
                        handle.request_id != reservation.request_id for handle in values):
                    raise ValueError("Receive reservation belongs to another request")
                reservation.consumed = True
                self.writes.remove(reservation)
                self.used["device"] -= reservation.size - total
                for handle, value in values.items():
                    self.records[handle] = Record(0, {"device": Replica(value, sizes[handle], ready)},
                                                  request_id=handle.request_id)
                return
            reserved = []
            for owner in {handle.request_id for handle in values} & self.backing.keys():
                size = sum(storage_bytes(value) for handle, value in values.items()
                           if handle.request_id == owner)
                if not self._backing_available(owner, size):
                    raise BufferError("Initial dependencies exceed request backing capacity")
            try:
                for handle, value in values.items():
                    size = storage_bytes(value)
                    accepted, credit = self._reserve("device", size)
                    if not accepted:
                        raise BufferError("Initial dependency set awaits capacity")
                    reserved.append((handle, Replica(value, size, ready, credit)))
            except BaseException:
                for _, replica in reserved:
                    self._drop("device", replica)
                self.reclaim()
                raise
            for handle, replica in reserved:
                self.records[handle] = Record(0, {"device": replica}, request_id=handle.request_id)

    def reserve_staging(self, size, *, request_id):
        """Reserve CPU source storage and pinned upload space before construction."""
        with self.lock:
            self.check_active()
            self.poll()
            if request_id not in self.backing or request_id in self.retiring:
                raise ValueError("Initial upload requires active request backing")
            if size > self.pinned_limit:
                raise ValueError("Initial metadata exceeds pinned staging budget")
            if self.pinned_used + size > self.pinned_limit:
                return None
            accepted, _ = self._reserve("host", size)
            if not accepted:
                self.reclaim("host")
                return None
            token = StagingReservation(size, request_id)
            self.staging.add(token)
            self.pinned_used += size
            self.pinned_peak = max(self.pinned_peak, self.pinned_used)
            return token

    def release_staging(self, token):
        with self.lock:
            if token.inflight:
                raise RuntimeError("Upload still owns its staging reservation")
            if token in self.staging:
                self.staging.remove(token)
                self.used["host"] -= token.size
                self.pinned_used -= token.size

    def register_initial_async(self, values, *, reservation, staging, ready=None):
        """Upload CPU leaves on the migration worker, then atomically register.

        CUDA leaves are already owned by reservation and are passed through.
        ready is only the source producer's event; never capture the caller's
        unrelated compute stream here. The returned future must be drained on
        cancellation before the caller releases request state.
        """
        with self.lock:
            self.check_active()
            if staging not in self.staging or staging.inflight:
                raise ValueError("Invalid initial staging reservation")
            if (reservation not in self.writes or reservation.consumed or reservation.inflight
                    or reservation.request_id != staging.request_id
                    or any(h.request_id != staging.request_id or h in self.records for h in values)):
                raise ValueError("Invalid initial device reservation")
            host = map_tensors(values, lambda t: t if t.device.type == "cpu" else None)
            if storage_bytes(host) > staging.size:
                raise ValueError("Initial CPU data exceeds staging reservation")
            if sum(storage_bytes(value) for value in values.values()) > reservation.size:
                raise ValueError("Initial data exceeds device reservation")
            staging.inflight = True
            reservation.inflight = True
            try:
                future = self._submit_transfer(self._initialize, values, reservation, staging, ready)
            except BaseException:
                staging.inflight = False
                reservation.inflight = False
                raise
            return future

    def _submit_transfer(self, operation, *args):
        # Cancellation of a queued executor Future would skip the operation's
        # finally block while its WorkItem still owns source tensors. Expose a
        # non-cancellable completion promise; request cancellation must drain it.
        completion = Future()
        completion.set_running_or_notify_cancel()
        submitted = self.worker.submit(operation, *args)

        def completed(future):
            try:
                result = future.result()
            except BaseException as error:
                _clear_exception_frames(error)
                completion.set_exception(error)
            else:
                completion.set_result(result)

        submitted.add_done_callback(completed)
        return completion

    def _upload_initial(self, values, ready):
        if self.stream is None:
            if ready is not None:
                ready.synchronize()
            return values
        torch.cuda.set_device(self.device)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            if ready is not None:
                self.stream.wait_event(ready)
            staged = result = None
            try:
                staged = map_storages(values, lambda t: t.pin_memory() if t.device.type == "cpu" else t)
                result = map_storages(staged, lambda t: t.to(self.device, non_blocking=True)
                                      if t.device.type == "cpu" else t)
                return result
            finally:
                # Includes partial uploads on failure; source storage remains owned.
                self.stream.synchronize()

    def _initialize(self, values, reservation, staging, ready):
        result = host = None
        try:
            result = self._upload_initial(values, ready)
            with self.lock:
                if self.stream is not None:
                    host = map_tensors(values, lambda t: t if t.device.type == "cpu" else None)
                    self.transferred_bytes += storage_bytes(host)
                if staging.request_id in self.retiring:
                    raise RuntimeError("Initial request retired during upload")
                reservation.inflight = False
                self.register_many(result, reservation=reservation)
        except BaseException as error:
            # A retained Future/error must not retain partial pinned/GPU copies
            # after the transfer has drained and its budget is returned.
            _clear_exception_frames(error)
            raise
        finally:
            with self.lock:
                reservation.inflight = False
                staging.inflight = False
                self.release_staging(staging)
            values = result = host = None
            self.notify()

    def poll(self):
        try:
            self._poll()
        except BaseException as error:
            # A failed transfer can follow successful ones in this same poll.
            # Their results now belong to records, not to the saved failure's
            # frame locals or completed Futures. Pending work stays managed.
            _clear_exception_frames(error)
            raise

    def _poll(self):
        with self.lock:
            for handle, record in [
                *list(self.records.items()),
                *((None, old) for old in self.old_records),
            ]:
                for location, operation in list(record.pending.items()):
                    future, source, size, credit = operation
                    if not future.done():
                        continue
                    del record.pending[location]
                    source.readers -= 1
                    self.pinned_used -= size
                    try:
                        value = future.result()
                    except BaseException:
                        self._drop(location, Replica(None, size, credit=credit))
                        raise
                    record.copies[location] = Replica(value, size, credit=credit)
                    self.transferred_bytes += size
                if record.retired and not record.pending:
                    for location, replica in list(record.copies.items()):
                        if replica.idle():
                            self._drop(location, replica)
                            del record.copies[location]
                    if not record.copies:
                        if handle is None:
                            self.old_records.remove(record)
                        else:
                            del self.records[handle]
            remaining = []
            for location, replica in self.garbage:
                if replica.idle():
                    self._drop(location, replica)
                else:
                    remaining.append((location, replica))
            self.garbage = remaining
            for key in list(self.retiring):
                # Zero-byte records also keep their ownership until retired.
                if (not any(record.request_id == key for record in
                            [*self.records.values(), *self.old_records])
                        and not any(write.request_id == key for write in self.writes)
                        and not any(token.request_id == key for token in self.staging)
                        and not any(replica.request_id == key for _, replica in self.garbage)):
                    retained = self.retirement_credits.get(key)
                    if retained is not None:
                        credit, event = retained
                        if event is not None and not event.query():
                            continue
                        credit.close()
                        del self.retirement_credits[key]
                    self.backing.pop(key, None)
                    self.retiring.remove(key)

    def _copy(self, source, location):
        # Waiting is restricted to this worker, never the dispatch/compute actor.
        if source.ready is not None:
            source.ready.synchronize()
        if self.stream is None:
            return map_storages(source.value, lambda tensor: tensor.clone())
        torch.cuda.set_device(self.device)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            if location == "host":

                def to_host(tensor):
                    result = torch.empty_like(tensor, device="cpu", pin_memory=True)
                    return result.copy_(tensor, non_blocking=True)

                staged = None
                try:
                    staged = map_storages(source.value, to_host)
                finally:
                    self.stream.synchronize()
                # Pageable backing releases scarce pinned staging after the copy.
                return map_storages(staged, lambda tensor: tensor.clone())
            staged = result = None
            try:
                staged = map_storages(source.value, lambda tensor: tensor.pin_memory())
                result = map_storages(staged, lambda tensor: tensor.to(self.device, non_blocking=True))
                return result
            finally:
                self.stream.synchronize()

    def prefetch(self, handle, *, version, location="device", reclaim=True, exclude=()):
        with self.lock:
            self.check_active()
            self.poll()
            record = self.records[handle]
            if record.retired or record.version != version:
                raise ValueError("Stale data version")
            self.records.move_to_end(handle)
            replica = record.copies.get(location)
            if replica is not None:
                return replica.ready is None or replica.ready.query()
            if location in record.pending:
                return False
            source = next(iter(record.copies.values()))
            if source.size > self.pinned_limit:
                raise ValueError("State exceeds pinned staging budget")
            if self.pinned_used + source.size > self.pinned_limit:
                return False
            claimed = self.prefetch_claim is not None and handle in self.prefetch_claim[0]
            accepted, credit = self._reserve(location, source.size, use_claim=claimed)
            if not accepted:
                if reclaim:
                    self.reclaim(location, exclude={handle, *exclude})
                return False
            source.readers += 1
            self.pinned_used += source.size
            self.pinned_peak = max(self.pinned_peak, self.pinned_used)
            try:
                future = self._submit_transfer(self._copy, source, location)
            except BaseException:
                source.readers -= 1
                self.pinned_used -= source.size
                self._drop(location, Replica(None, source.size, credit=credit))
                raise
            record.pending[location] = (future, source, source.size, credit)
            future.add_done_callback(lambda _: self.notify())
            return False

    def acquire(self, handle, *, version, location="device"):
        with self.lock:
            if not self.prefetch(handle, version=version, location=location):
                return None
            replica = self.records[handle].copies[location]
            replica.readers += 1
            if location == "device":
                record_stream(replica.value)
            return DataLease(handle, version, location, replica)

    def acquire_many(self, requirements, *, output_bytes=0):
        """Prefetch a working set without evicting another member of that set."""
        with self.lock:
            self.check_active()
            self.poll()
            protected = set(requirements)
            needed = output_bytes + sum(self.size(handle) for handle in requirements)
            if needed > self.limits["device"]:
                raise ValueError("Dependency set and output exceed device working-set budget")
            if self.prefetch_claim is None:
                self.prefetch_claim = (dict(requirements), output_bytes)
            owns_claim = self.prefetch_claim == (requirements, output_bytes)
            if not owns_claim and any(
                "device" not in self.records[handle].copies for handle in requirements
            ):
                return None
            ready = True
            for handle, version in requirements.items():
                if not self.prefetch(handle, version=version, exclude=protected):
                    ready = False
            if not ready:
                return None
            owners = {handle.request_id for handle in requirements}
            owner = next(iter(owners)) if len(owners) == 1 else None
            owner = owner if owner in self.backing else None
            reservation = self.reserve_output(output_bytes, exclude=protected, use_claim=owns_claim,
                                              request_id=owner)
            if reservation is None:
                return None
            leases = []
            for handle, version in requirements.items():
                replica = self.records[handle].copies["device"]
                replica.readers += 1
                record_stream(replica.value)
                leases.append(DataLease(handle, version, "device", replica))
            if owns_claim:
                self.prefetch_claim = None
            return leases, reservation

    def size(self, handle):
        with self.lock:
            return next(iter(self.records[handle].copies.values())).size

    def release(self, lease, *, event=None):
        with self.lock:
            if lease.closed:
                raise RuntimeError("Data lease already released")
            if event is not None:
                lease.replica.uses.append(event)
            lease.replica.readers -= 1
            lease.closed = True

    def reserve_output(self, size, *, exclude=(), use_claim=False, request_id=None):
        with self.lock:
            self.check_active()
            self.poll()
            if not self._backing_available(request_id, size):
                return None
            accepted, credit = self._reserve("device", size, use_claim=use_claim)
            if not accepted:
                self.reclaim(exclude=exclude)
                return None
            reservation = WriteReservation(size, credit, request_id=request_id)
            self.writes.add(reservation)
            return reservation

    def discard_output(self, reservation, *, value=None, ready=None):
        with self.lock:
            if reservation.inflight:
                raise RuntimeError("Initial upload still owns device reservation")
            if not reservation.consumed:
                reservation.consumed = True
                self.writes.discard(reservation)
                self.garbage.append(
                    ("device", Replica(value, reservation.size, ready, reservation.credit,
                                       request_id=reservation.request_id))
                )
                self.poll()

    def publish(self, handle, value, *, previous_version, version, ready=None, reservation=None):
        with self.lock:
            self.poll()
            record = self.records[handle]
            if (
                record.retired
                or record.version != previous_version
                or version != previous_version + 1
            ):
                raise ValueError("Duplicate, stale or skipped state publication")
            size = storage_bytes(value)
            if reservation is None:
                owner = handle.request_id if handle.request_id in self.backing else None
                reservation = self.reserve_output(size, request_id=owner)
            if reservation is None:
                raise BufferError("Reserve space for both update input and output")
            if (reservation not in self.writes or reservation.consumed or reservation.inflight
                    or reservation.size != size
                    or (reservation.request_id is not None and reservation.request_id != handle.request_id)):
                raise ValueError("Invalid output reservation")
            reservation.consumed = True
            self.writes.discard(reservation)
            credit = reservation.credit
            record.retired = True
            self.old_records.append(record)
            self.records[handle] = Record(version, {"device": Replica(value, size, ready, credit)},
                                          request_id=handle.request_id)
            self.poll()

    def evict(self, handle, *, location="device"):
        with self.lock:
            self.poll()
            record = self.records[handle]
            replica = record.copies.get(location)
            if replica is None:
                return True
            if not replica.idle() or record.pending:
                return False
            other = "host" if location == "device" else "device"
            if other not in record.copies:
                if location == "device":
                    # Reclaim redundant host copies before asking for another
                    # offload; never move a sole host copy back just to evict it.
                    self.reclaim("host")
                self.prefetch(handle, version=record.version, location=other, reclaim=False)
                return False
            self._drop(location, replica)
            del record.copies[location]
            return True

    def reclaim(self, location="device", *, exclude=None):
        with self.lock:
            excluded = {exclude} if isinstance(exclude, DataHandle) else set(exclude or ())
            if location == "device" and self.prefetch_claim is not None:
                excluded.update(self.prefetch_claim[0])
            for handle, record in list(self.records.items()):
                if location == "host" and "device" not in record.copies:
                    continue
                if handle not in excluded and not record.retired and location in record.copies:
                    if self.evict(handle, location=location):
                        return True
            return False

    def retire(self, handle):
        with self.lock:
            if self.prefetch_claim is not None and handle in self.prefetch_claim[0]:
                self.prefetch_claim = None
            if handle in self.records:
                self.records[handle].retired = True
            self.poll()

    def retire_request(self, request_id, *, credit=None, event=None):
        """Retain an ingress pool credit until managed state and compute retire."""
        with self.lock:
            if credit is not None:
                if request_id in self.retirement_credits:
                    raise ValueError("Request already owns a retirement credit")
                self.retirement_credits[request_id] = (credit, event)
            self.retiring.add(request_id)
            if self.prefetch_claim is not None and any(
                handle.request_id == request_id for handle in self.prefetch_claim[0]
            ):
                self.prefetch_claim = None
            for handle, record in self.records.items():
                if handle.request_id == request_id:
                    record.retired = True
            self.poll()

    def snapshot(self):
        with self.lock:
            self.poll()
            return dict(
                used=dict(self.used),
                peak=dict(self.peak),
                pinned_bytes=self.pinned_used,
                pinned_peak=self.pinned_peak,
                transferred_bytes=self.transferred_bytes,
                initial_staging_bytes=sum(t.size for t in self.staging),
                initial_uploads=sum(t.inflight for t in self.staging),
                records=len(self.records),
                prefetch_reserved_bytes=self._claim_deficit(),
                backing_reserved_bytes=sum(self.backing.values()),
            )

    def close(self):
        with self.lock:
            self.closed = True
            self.prefetch_claim = None
            self.retiring.update(self.backing)
        self.worker.shutdown(wait=True)
        errors = []

        def drain():
            # A failed transfer is removed by poll() before it raises. Keep
            # draining the other completed transfers and their staging credits.
            while True:
                pending = sum(len(record.pending) for record in
                              [*self.records.values(), *self.old_records])
                try:
                    self.poll()
                    return
                except Exception as error:
                    errors.append(error)
                remaining = sum(len(record.pending) for record in
                                [*self.records.values(), *self.old_records])
                if remaining >= pending:
                    return

        def synchronize(replica):
            for event in [replica.ready, *replica.uses]:
                if event is not None:
                    try:
                        event.synchronize()
                    except Exception as error:
                        errors.append(error)

        with self.lock:
            drain()
            for token in list(self.staging):
                self.release_staging(token)
            for reservation in list(self.writes):
                try:
                    self.discard_output(reservation)
                except Exception as error:
                    errors.append(error)
            for record in [*self.records.values(), *self.old_records]:
                record.retired = True
                for replica in record.copies.values():
                    if replica.readers:
                        errors.append(RuntimeError("Outstanding data lease at shutdown"))
                    synchronize(replica)
            for _, replica in self.garbage:
                synchronize(replica)
            for _, event in self.retirement_credits.values():
                synchronize(Replica(None, 0, ready=event))
            drain()
            if not self.records and not self.old_records and not self.garbage and self.pool_credit:
                self.pool_credit.close()
                self.pool_credit = None
        if errors:
            raise ExceptionGroup("Request data cleanup failed", errors)

    def release_on_current_stream(self, lease):
        self.release(lease, event=ready_event(self.device))
