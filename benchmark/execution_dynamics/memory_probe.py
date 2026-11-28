"""Scalar-only diagnostic; shared storage counted once across categories."""

import collections
import dataclasses
import json
import time

import torch


class MemoryProbe:
    def __init__(self, root, model, templates, get_scheduler):
        self.path = root / "rank0-memory.jsonl"
        self.model = model
        self.templates = templates
        self.get_scheduler = get_scheduler

    def sample(self, label, extra=None):
        s = self.get_scheduler()
        seen = set()
        stores = {}
        categories = {}

        def visit(x, category):
            if id(x) in seen:
                return
            seen.add(id(x))
            if isinstance(x, torch.Tensor):
                if x.device.type == "cuda":
                    st = x.untyped_storage()
                    key = (str(x.device), st.data_ptr())
                    size = st.nbytes()
                    if key not in stores:
                        stores[key] = size
                        categories[category] = categories.get(category, 0) + size
            elif isinstance(x, torch.nn.Module):
                return
            elif isinstance(x, dict):
                for v in list(x.values()):
                    visit(v, category)
            elif isinstance(x, (list, tuple, collections.deque)):
                for v in list(x):
                    visit(v, category)
            elif dataclasses.is_dataclass(x) and not isinstance(x, type):
                for f in dataclasses.fields(x):
                    visit(getattr(x, f.name), category)

        parameters = list(self.model.parameters())
        buffers = list(self.model.buffers())
        visit(parameters, "weights")
        visit(buffers, "model_buffers")
        visit(self.templates, "templates_shared_arguments")
        requests = []
        if s is not None:
            for key, r in list(s.active.items()):
                state = r.state
                hidden = state.get("hidden") if isinstance(state, dict) else None
                requests.append(
                    dict(
                        id=key,
                        step=state.get("step") if isinstance(state, dict) else None,
                        inflight=r.inflight,
                        has_state=state is not None,
                        hidden_storage_bytes=hidden.untyped_storage().nbytes()
                        if hidden is not None
                        else 0,
                        hidden_storage_ptr=hidden.untyped_storage().data_ptr()
                        if hidden is not None
                        else None,
                    )
                )
                visit(state, "active_request_state")
            for task, (r, phase) in list(s.io_tasks.items()):
                if task.done() and not task.cancelled() and task.exception() is None:
                    visit(task.result(), "io_results_" + phase)
            visit(s.ingress, "ingress_prepared")
            visit(s.ready, "ready_prepared")
            for future, (r, p) in list(s.tasks.items()):
                visit(p, "inflight_prepared")
                if future.done() and not future.cancelled() and future.exception() is None:
                    visit(future.result(), "returned_uncommitted")
            counts = dict(
                active=len(s.active),
                pending=len(s.pending),
                inflight=len(s.tasks),
                io=len(s.io_tasks),
                ready=sum(map(len, s.ready.values())),
                ingress=sum(map(len, s.ingress.values())),
            )
        else:
            counts = {}
        memberships = {}
        if s is not None:
            memberships = {
                name: [[r.key, p.step] for bucket in queues.values() for r, p in bucket]
                for name, queues in [("ready", s.ready), ("ingress", s.ingress)]
            }
            memberships["inflight"] = [[r.key, p.step] for r, p in s.tasks.values()]
            memberships["io"] = [[r.key, phase] for r, phase in s.io_tasks.values()]
        visit(extra, "failing_operation_payload")
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        free, total = torch.cuda.mem_get_info()
        row = dict(
            time=time.time(),
            label=label,
            counts=counts,
            queue_memberships=memberships,
            requests=requests,
            exclusive_storage_bytes=categories,
            known_storage_bytes=sum(stores.values()),
            allocated_bytes=allocated,
            reserved_bytes=reserved,
            reserved_minus_allocated_bytes=reserved - allocated,
            unattributed_allocated_bytes=allocated - sum(stores.values()),
            device_free_bytes=free,
            device_total_bytes=total,
        )
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
