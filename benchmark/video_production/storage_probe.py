"""Low-frequency residency inventory. Never wait for a GPU event or manager lock."""

import threading
import time
import weakref
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def storage_probe(observer):
    from monowire.memory import storage_bytes
    from monowire.residency import RequestDataManager

    managers = weakref.WeakSet()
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
            if now - last_sample < observer.interval:
                return
            last_sample = now
            current = list(managers)
        for manager in current:
            if not manager.lock.acquire(blocking=False):
                observer.emit("request_storage_sample_skipped", reason="lock_busy")
                continue
            roots, replicas = {}, []
            try:
                records = [(f"{h.request_id}/{h.name}", r) for h, r in manager.records.items()]
                records += [(f"old/{i}", r) for i, r in enumerate(manager.old_records)]
                for name, record in records:
                    for location, replica in record.copies.items():
                        key = f"{name}/v{record.version}/{location}"
                        roots[key] = replica.value
                        replicas.append(dict(key=key, version=record.version, location=location,
                                             retired=record.retired, bytes=replica.size,
                                             readers=replica.readers, use_events=len(replica.uses)))
                values = dict(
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
                    garbage_bytes=sum(rep.size for _, rep in manager.garbage),
                    multi_copy_records=sum(len(r.copies) > 1 for _, r in records),
                    extra_replica_bytes=sum(sum(rep.size for rep in r.copies.values())
                                            - next(iter(r.copies.values())).size
                                            for _, r in records if r.copies),
                    retiring_requests=len(manager.retiring), replicas=replicas,
                )
            finally:
                manager.lock.release()
            # Brief strong references protect this snapshot; no payload copy or
            # hashing is performed and no reference escapes the sampling call.
            for replica in replicas:
                replica["physical_storage_bytes"] = storage_bytes(roots[replica["key"]])
            observer.emit("request_storage", **values)
            observer.storage(f"managed_storage/{id(manager)}", **roots)

    with patch.object(RequestDataManager, "__init__", initialize), patch.object(observer, "memory", memory):
        yield
