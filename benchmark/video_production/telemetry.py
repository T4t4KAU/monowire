"""Bounded, symmetric observers for both backends. Never serialize tensor payloads.

Host ranges are asynchronous submission intervals, NOT GPU compute durations.
Storage observations cover explicit Python roots, NOT all allocator/C++ memory.
"""

import dataclasses
import json
import os
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path


def tensor_metadata(value):
    import torch

    rows, seen = [], set()

    def walk(obj, path, depth=0):
        if isinstance(obj, torch.Tensor):
            if obj.layout != torch.strided or obj.device.type not in {"cpu", "cuda"}:
                return
            storage = obj.untyped_storage()
            rows.append(
                dict(
                    path=path,
                    device=str(obj.device),
                    shape=list(obj.shape),
                    dtype=str(obj.dtype),
                    payload_bytes=obj.numel() * obj.element_size(),
                    storage_bytes=storage.nbytes(),
                    pointer=storage.data_ptr(),
                    pinned=obj.is_pinned() if obj.device.type == "cpu" else False,
                )
            )
            return
        if depth > 12 or id(obj) in seen or isinstance(obj, torch.nn.Module):
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            for key, child in list(obj.items()):
                walk(child, f"{path}.{key}", depth + 1)
        elif isinstance(obj, (list, tuple, deque)):
            for i, child in enumerate(list(obj)):
                walk(child, f"{path}.{i}", depth + 1)
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            for field in dataclasses.fields(obj):
                walk(getattr(obj, field.name), f"{path}.{field.name}", depth + 1)
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            walk(vars(obj), path, depth + 1)

    walk(value, "root")
    unique, groups = {}, Counter()
    for row in rows:
        key = (row["device"], row["pointer"], row["storage_bytes"])
        if key not in unique:
            unique[key] = row
            groups[row["device"]] += row["storage_bytes"]
    return dict(
        unique_bytes=dict(groups),
        storages=len(unique),
        tensors=rows,
        visible_pinned_bytes=sum(row["storage_bytes"] for row in unique.values() if row["pinned"]),
    )


def process_memory():
    result = {}
    for filename, wanted in (
        ("status", {"VmRSS", "VmHWM", "VmLck", "VmPin"}),
        ("smaps_rollup", {"Pss", "Private_Clean", "Private_Dirty", "Swap"}),
    ):
        try:
            for line in Path(f"/proc/self/{filename}").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in wanted:
                    result[key + "_bytes"] = int(value.split()[0]) * 1024
                elif key == "NSpid":
                    result["namespace_pids"] = [int(pid) for pid in value.split()]
        except (FileNotFoundError, PermissionError):
            pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"MemAvailable", "MemTotal"}:
                result["host_" + key + "_bytes"] = int(value.split()[0]) * 1024
    except OSError:
        pass
    return result


def storage_metadata(roots):
    """Capture tensor and allocator metadata at the same sampling boundary."""
    import torch

    details = tensor_metadata(roots)
    if torch.cuda.is_initialized():
        device = f"cuda:{torch.cuda.current_device()}"
        allocated = torch.cuda.memory_allocated()
        details.update(allocated_bytes=allocated,
                       allocated_minus_explicit_cuda_bytes=(
                           allocated - details["unique_bytes"].get(device, 0)))
    return details


def device_memory_sample(nvml, handle, processes):
    """Device totals remain useful when NVML exposes host-namespace PIDs."""
    info = nvml.nvmlDeviceGetMemoryInfo(handle)
    uuid = nvml.nvmlDeviceGetUUID(handle)
    result = dict(uuid=uuid.decode() if isinstance(uuid, bytes) else uuid,
                  device_used_bytes=info.used, device_total_bytes=info.total,
                  compute_processes=[dict(pid=p.pid, bytes=p.usedGpuMemory
                                          if isinstance(p.usedGpuMemory, int)
                                          and 0 <= p.usedGpuMemory <= info.total else None)
                                     for p in processes])
    try:
        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        result.update(gpu_utilization_percent=util.gpu, memory_utilization_percent=util.memory)
    except Exception as exc:
        result["utilization_error"] = type(exc).__name__
    try:
        result["power_milliwatts"] = nvml.nvmlDeviceGetPowerUsage(handle)
    except Exception as exc:
        result["power_error"] = type(exc).__name__
    return result


class Observer:
    def __init__(
        self,
        output,
        rank,
        *,
        diagnostic=False,
        interval=1.0,
        capture_phase="dit",
        capture_skip=50,
        capture_count=100,
        nvtx=False,
    ):
        self.rank = rank
        self.diagnostic = diagnostic
        self.nvtx = nvtx
        self.interval = interval
        self.capture_phase = capture_phase
        self.capture_skip = capture_skip
        self.capture_count = capture_count
        self.capture_calls = 0
        self.capture_active = False
        self.capture_finished = False
        self._phase_context = threading.local()
        self._owner_thread = threading.get_ident()
        self.phase = "initialize"
        self.lock = threading.RLock()
        self.stream = (Path(output) / f"events-rank{rank}.jsonl").open("w", buffering=1)
        self.stop = threading.Event()
        self.thread = None
        self.peaks = Counter()
        self.gpu_events = deque()
        self.completed = set()
        self.nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
        except Exception as exc:
            self.emit("nvml_unavailable", reason=type(exc).__name__)

    @property
    def phase(self):
        default = "initialize" if threading.get_ident() == self._owner_thread else "background"
        return getattr(self._phase_context, "phase", default)

    @phase.setter
    def phase(self, value):
        self._phase_context.phase = value

    def emit(self, event, **values):
        with self.lock:
            self.stream.write(
                json.dumps(
                    dict(
                        event=event,
                        rank=self.rank,
                        pid=os.getpid(),
                        thread_id=threading.get_native_id(),
                        thread_name=threading.current_thread().name,
                        monotonic_ns=time.monotonic_ns(),
                        unix_ns=time.time_ns(),
                        phase=self.phase,
                        **values,
                    )
                )
                + "\n"
            )

    def memory(self, label="periodic"):
        now = time.monotonic()
        if not label.endswith(("_start", "_end")):
            with self.lock:
                if now - getattr(self, "_last_memory_sample", float("-inf")) < self.interval:
                    return
                self._last_memory_sample = now
        import torch

        values = process_memory()
        if torch.cuda.is_initialized():
            values.update(
                allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                allocator_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                allocator_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
        if self.nvml is not None:
            devices = []
            device_totals = []
            try:
                for index in range(self.nvml.nvmlDeviceGetCount()):
                    handle = self.nvml.nvmlDeviceGetHandleByIndex(index)
                    processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                    if self.rank == 0:
                        device_totals.append(device_memory_sample(self.nvml, handle, processes))
                    for process in processes:
                        if process.pid != os.getpid():
                            continue
                        info = self.nvml.nvmlDeviceGetMemoryInfo(handle)
                        uuid = self.nvml.nvmlDeviceGetUUID(handle)
                        process_bytes = process.usedGpuMemory
                        if (
                            not isinstance(process_bytes, int)
                            or not 0 <= process_bytes <= info.total
                        ):
                            process_bytes = None
                        devices.append(
                            dict(
                                uuid=uuid.decode() if isinstance(uuid, bytes) else uuid,
                                process_bytes=process_bytes,
                                device_used_bytes=info.used,
                                device_total_bytes=info.total,
                            )
                        )
                values["nvml"] = devices
                if self.rank == 0:
                    # Explicitly device-wide, never misattribute another PID's
                    # memory to this rank when PID namespaces differ.
                    values["nvml_devices"] = device_totals
                # These are this process's observed allocations, not a sum of
                # all GPUs' independent peaks. UUID-level device totals remain raw.
                if devices and all(item["process_bytes"] is not None for item in devices):
                    values["nvml_process_bytes"] = sum(item["process_bytes"] for item in devices)
            except Exception as exc:
                values["nvml_error"] = type(exc).__name__
        with self.lock:
            for key, value in values.items():
                if isinstance(value, int):
                    self.peaks[key] = max(self.peaks[key], value)
        self.emit("memory", label=label, **values)

    def start(self):
        import torch

        device = torch.cuda.current_device()

        def sample():
            torch.cuda.set_device(device)
            while not self.stop.is_set():
                try:
                    self.memory()
                except Exception as exc:
                    self.emit("memory_error", reason=repr(exc))
                self.stop.wait(self.interval)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def storage(self, label, *, roots_factory=None, **roots):
        if self.diagnostic:
            now = time.monotonic()
            last = getattr(self, "_storage_sample_times", {})
            if now - last.get(label, float("-inf")) < self.interval:
                return
            last[label] = now
            self._storage_sample_times = last
            if roots_factory is not None:
                roots.update(roots_factory())
            self.storage_snapshot(label, storage_metadata(roots))

    def storage_snapshot(self, label, details):
        """Emit previously captured metadata without retaining tensor payloads."""
        if self.diagnostic:
            self.emit("storage", label=label, **details)

    def drain_gpu_events(self, *, wait=False):
        while True:
            with self.lock:
                if not self.gpu_events:
                    return
                start, end, label = self.gpu_events[0]
                if not wait and not end.query():
                    return
                self.gpu_events.popleft()
            if wait:
                end.synchronize()
            self.emit(
                "cuda_stream_interval",
                name=label,
                milliseconds=start.elapsed_time(end),
                scope="current-stream interval; may include dependencies, not kernel busy time",
            )

    @contextmanager
    def span(self, name, *, category=None, gpu=False, **metadata):
        import torch

        previous = self.phase
        if category:
            self.phase = category
        capture = category == self.capture_phase
        if capture:
            self.capture_calls += 1
            if self.nvtx and self.capture_calls == self.capture_skip + 1:
                torch.cuda.profiler.start()
                self.capture_active = True
                self.emit("capture_start")
        start_ns = time.monotonic_ns()
        start = end = None
        if self.diagnostic and gpu:
            self.drain_gpu_events()
            # Bounded event retention; synchronization only in diagnostic runs.
            if len(self.gpu_events) >= 256:
                self.drain_gpu_events(wait=True)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        if self.nvtx:
            identifiers = metadata.get("ids", metadata.get("request_id", ""))
            torch.cuda.nvtx.range_push(
                f"{name}|rank={self.rank}|span={start_ns}|requests={identifiers}"
            )
        try:
            yield
        finally:
            if end is not None:
                end.record()
                with self.lock:
                    self.gpu_events.append((start, end, name))
            if self.nvtx:
                torch.cuda.nvtx.range_pop()
            self.emit(
                "host_range",
                name=name,
                category=category,
                start_ns=start_ns,
                end_ns=time.monotonic_ns(),
                **metadata,
            )
            if (
                capture
                and self.capture_active
                and self.capture_calls >= (self.capture_skip + self.capture_count)
            ):
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
                self.capture_active = False
                self.capture_finished = True
                self.emit("capture_end")
            self.phase = previous

    def consume(self, request_id, output, expected):
        """Validate decoded tensors on their current device and return metadata only."""
        import torch

        if request_id in self.completed:
            raise ValueError(f"Duplicate decoded output: {request_id}")
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise ValueError("Expected decoded video/audio pair")
        video, audio = output
        shape = (1, expected["frames"], expected["height"], expected["width"], 3)
        if not isinstance(video, torch.Tensor) or tuple(video.shape) != shape:
            raise ValueError(
                f"{request_id}: decoded video shape {getattr(video, 'shape', None)} != {shape}"
            )
        if video.dtype != torch.uint8:
            raise ValueError(f"Unexpected decoded video dtype: {video.dtype}")
        if (
            not isinstance(audio, torch.Tensor)
            or not audio.numel()
            or not torch.isfinite(audio).all()
        ):
            raise ValueError(f"{request_id}: invalid decoded audio")
        result = dict(
            id=request_id,
            video_shape=list(video.shape),
            video_dtype=str(video.dtype),
            video_bytes=video.numel() * video.element_size(),
            audio_shape=list(audio.shape),
            audio_bytes=audio.numel() * audio.element_size(),
            finite=True,
            seed=expected["seed"],
            frames=expected["frames"],
        )
        self.completed.add(request_id)
        self.emit("decoded", **result)
        return result

    def close(self):
        import torch

        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)
        try:
            self.drain_gpu_events(wait=True)
            if self.capture_active:
                torch.cuda.profiler.stop()
                self.capture_active = False
            self.memory("final")
        finally:
            self.stream.close()
            if self.nvml is not None:
                self.nvml.nvmlShutdown()
