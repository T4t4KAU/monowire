"""Sample Python-visible CUDA storages; never retain tensor values between samples.

Counts are sampled observations, not a proof of the instantaneous global peak.
Allocator residuals include C++-only allocations and asynchronous lifetimes.
"""

import dataclasses
import gc
import json
import sys
import threading
import time
import warnings
from collections import deque

import torch


class ResidencyProbe:
    def __init__(self, root, rank, model, templates):
        self.path = root / f"residency-rank{rank}.jsonl"
        self.rank = rank
        self.device = torch.cuda.current_device()
        self.fixed = {}
        for name, values in [
            ("weights", list(model.parameters())),
            ("model_buffers", list(model.buffers())),
        ]:
            for tensor in values:
                if tensor.is_cuda:
                    self.fixed[tensor.untyped_storage().data_ptr()] = name
        self.templates = templates
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        torch.cuda.set_device(self.device)
        while not self.stop_event.is_set():
            try:
                self.sample()
            except Exception as exc:
                with self.path.open("a") as stream:
                    stream.write(json.dumps({"error": repr(exc), "time": time.monotonic()}) + "\n")
            self.stop_event.wait(0.1)

    def sample(self, label="periodic"):
        with self.lock:
            self._sample(label)

    def _sample(self, label):
        start = time.monotonic()
        stores = {}
        cpu_stores = {}
        unreadable = {}

        def tensor_info(value, owner=None):
            if not isinstance(value, torch.Tensor) or value.device.type not in ("cpu", "cuda"):
                return
            if value.is_cuda and value.device.index != self.device:
                return
            try:
                storage = value.untyped_storage()
                ptr = storage.data_ptr()
            except (RuntimeError, NotImplementedError) as exc:
                unreadable[id(value)] = dict(type=type(value).__name__, reason=str(exc))
                return
            table = stores if value.is_cuda else cpu_stores
            entry = table.setdefault(
                ptr,
                dict(
                    bytes=storage.nbytes(),
                    device=str(value.device),
                    fixed=self.fixed.get(ptr) if value.is_cuda else None,
                    views=[],
                    owners=[],
                ),
            )
            shape = list(value.shape)
            view = dict(shape=shape, dtype=str(value.dtype), offset=value.storage_offset())
            if view not in entry["views"]:
                entry["views"].append(view)
            if owner and owner not in entry["owners"]:
                entry["owners"].append(owner)

        # Walk explicit roots for ownership, without traversing model parameters twice.
        def walk(value, owner, depth, seen):
            if depth < 0:
                return
            if isinstance(value, torch.Tensor):
                tensor_info(value, owner)
                return
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, dict):
                for key, child in list(value.items()):
                    walk(child, f"{owner}.{str(key)[:80]}", depth - 1, seen)
            elif isinstance(value, (list, tuple, deque)):
                for index, child in enumerate(list(value)):
                    walk(child, f"{owner}[{index}]", depth - 1, seen)
            elif dataclasses.is_dataclass(value) and not isinstance(value, type):
                for field in dataclasses.fields(value):
                    walk(getattr(value, field.name), f"{owner}.{field.name}", depth - 1, seen)
            elif type(value).__module__.startswith("monowire") and hasattr(value, "__dict__"):
                walk(vars(value), owner, depth - 1, seen)

        walk(self.templates, "templates_shared_arguments", 7, set())
        frames = sys._current_frames()
        for frame in frames.values():
            while frame:
                filename = frame.f_code.co_filename
                if filename != __file__ and (
                    "monowire" in filename or "execution_dynamics" in filename
                ):
                    for name, value in list(frame.f_locals.items()):
                        walk(value, f"{filename}:{frame.f_code.co_name}:{name}", 5, set())
                frame = frame.f_back
        del frames
        # Find live Python CUDA tensors not reachable through the selected roots.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            objects = gc.get_objects()
            for value in objects:
                tensor_info(value)
            del objects
        allocated = torch.cuda.memory_allocated()
        hidden = [
            entry
            for entry in stores.values()
            if not entry["fixed"]
            and any(
                len(view["shape"]) == 2 and view["shape"][-1] == 5376 for view in entry["views"]
            )
        ]
        allocator = {}
        for segment in torch.cuda.memory_snapshot():
            if segment.get("device") != self.device:
                continue
            for block in segment.get("blocks", []):
                state = block["state"]
                allocator[state] = allocator.get(state, 0) + block["size"]
        row = dict(
            label=label,
            allocator_state_bytes=allocator,
            unreadable_tensors=list(unreadable.values()),
            rank=self.rank,
            start=start,
            end=time.monotonic(),
            allocated_bytes=allocated,
            reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            visible_storage_bytes=sum(entry["bytes"] for entry in stores.values()),
            hidden_shaped_storage_count=len(hidden),
            hidden_shaped_storage_bytes=sum(entry["bytes"] for entry in hidden),
            storages=stores,
            cpu_storages=cpu_stores,
            visible_cpu_storage_bytes=sum(entry["bytes"] for entry in cpu_stores.values()),
        )
        with self.path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def close(self):
        self.stop_event.set()
        self.thread.join()
