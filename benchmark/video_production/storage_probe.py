"""Low-frequency residency inventory. Never wait for a GPU event or manager lock."""

import threading
import time
import weakref
from contextlib import contextmanager
from unittest.mock import patch


def _snapshot(manager):
    """Return metadata only while the caller holds the residency lock.

    Keep payload references in this frame so they disappear before the caller
    unlocks and allows retirement/eviction to return their capacity.
    """
    from monowire.memory import storage_bytes

    from .telemetry import storage_metadata

    roots, replicas = {}, []
    resident = {"device": [], "host": []}
    records = [(f"{h.request_id}/{h.name}", r) for h, r in manager.records.items()]
    records += [(f"old/{i}", r) for i, r in enumerate(manager.old_records)]
    for name, record in records:
        for location, replica in record.copies.items():
            key = f"{name}/v{record.version}/{location}"
            roots[key] = replica.value
            resident[location].append(replica.value)
            replicas.append(dict(key=key, version=record.version, location=location,
                                 retired=record.retired, bytes=replica.size,
                                 physical_storage_bytes=storage_bytes(replica.value),
                                 readers=replica.readers, use_events=len(replica.uses)))
    for index, (location, replica) in enumerate(manager.garbage):
        resident[location].append(replica.value)
        roots[f"garbage/{index}/{location}"] = replica.value
    values = dict(
        physical_resident_bytes={key: storage_bytes(values) for key, values in resident.items()},
        manager=id(manager), device=str(manager.device), limits=dict(manager.limits),
        used=dict(manager.used), peak=dict(manager.peak), pinned_limit=manager.pinned_limit,
        pinned_bytes=manager.pinned_used, pinned_peak=manager.pinned_peak,
        backing_reserved_bytes=sum(manager.backing.values()),
        backing_requests=len(manager.backing), transferred_bytes=manager.transferred_bytes,
        write_reserved_bytes=sum(w.size for w in manager.writes),
        initial_staging_bytes=sum(t.size for t in manager.staging),
        initial_uploads=sum(t.inflight for t in manager.staging),
        pending_operations=sum(len(r.pending) for _, r in records),
        pending_bytes=sum(op[2] for _, r in records for op in r.pending.values()),
        pending_by_location={loc: sum(r.pending[loc][2] for _, r in records if loc in r.pending)
                             for loc in resident},
        garbage_by_location={loc: sum(rep.size for where, rep in manager.garbage if where == loc)
                             for loc in resident},
        garbage_bytes=sum(rep.size for _, rep in manager.garbage),
        multi_copy_records=sum(len(r.copies) > 1 for _, r in records),
        extra_replica_bytes=sum(sum(rep.size for rep in r.copies.values())
                                - next(iter(r.copies.values())).size
                                for _, r in records if r.copies),
        retiring_requests=len(manager.retiring), replicas=replicas,
    )
    return values, storage_metadata(roots)


@contextmanager
def storage_probe(observer):
    from monowire.residency import RequestDataManager

    managers = weakref.WeakSet()
    sampled_live = weakref.WeakSet()
    registry_lock = threading.Lock()
    original_init, original_memory = RequestDataManager.__init__, observer.memory
    last_sample = float("-inf")

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        with registry_lock:
            managers.add(self)

    def memory(label="periodic"):
        nonlocal last_sample
        original_memory(label)
        now = time.monotonic()
        with registry_lock:
            current = list(managers)
            if now - last_sample < observer.interval:
                # A short smoke still needs evidence from its first live DiT step.
                if label != "H3StageAdapter/compute":
                    return
                current = [manager for manager in current if manager not in sampled_live]
                if not current:
                    return
            last_sample = now
        for manager in current:
            if not manager.lock.acquire(blocking=False):
                observer.emit("request_storage_sample_skipped", reason="lock_busy")
                continue
            try:
                values, details = _snapshot(manager)
            except BaseException as error:
                from monowire.channels import _clear_exception_frames

                _clear_exception_frames(error)
                raise
            finally:
                manager.lock.release()
            if values["backing_requests"] and any(not r["retired"] and r["bytes"] for r in values["replicas"]):
                with registry_lock:
                    sampled_live.add(manager)
            observer.emit("request_storage", **values)
            observer.storage_snapshot(f"managed_storage/{id(manager)}", details)

    with patch.object(RequestDataManager, "__init__", initialize), patch.object(observer, "memory", memory):
        yield
