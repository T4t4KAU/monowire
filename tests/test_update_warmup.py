"""Warm the real output-head dtype/shape, without loading model weights."""
import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from benchmark.video_production.update_warmup import warmup_updates
from monowire.memory import storage_bytes
from monowire.residency import RequestDataManager


class UpdateWarmupTests(unittest.TestCase):
    def test_native_fp32_heads_and_workload_shapes_are_fully_reserved(self):
        module = ModuleType("vllm_omni.model_executor.models.minimax_h3.encoder_processing")
        module.resolve_minimax_h3_shape = lambda *args: (32, 64, 124, 3, 5)
        manager = RequestDataManager("cpu", gpu_bytes=65536, cpu_bytes=65536, pinned_bytes=65536)
        tail = SimpleNamespace(manager=manager, device="cpu", config=SimpleNamespace(update_kernel="fused"))
        runtime = SimpleNamespace(stage=SimpleNamespace(tail_updates=tail))
        events = []
        observer = SimpleNamespace(span=lambda *a, **k: nullcontext(),
                                   emit=lambda *a, **k: events.append((a, k)))
        calls = []

        def update(latents, predictions, static, schedule, *, kernel):
            calls.append(True)
            self.assertEqual(kernel, "fused")
            self.assertEqual(tuple(latents["video"].shape), (8, 96))
            self.assertEqual(tuple(latents["audio"].shape), (10, 32))
            self.assertTrue(all(v.dtype == torch.float32 for v in predictions.values()))
            output = {k: torch.empty_like(v) for k, v in latents.items()}
            status = torch.zeros((), dtype=torch.int32)
            self.assertEqual(manager.used["device"], storage_bytes((latents, predictions, static, output, status)))
            return SimpleNamespace(status=status, **output)

        rows = [dict(frames=124, height=32, width=64)] * 2
        try:
            with (patch.dict(sys.modules, {module.__name__: module}),
                  patch("benchmark.video_production.update_warmup.sampling_for", side_effect=lambda r: r),
                  patch("benchmark.video_production.update_warmup.make_image", return_value=None),
                  patch("monowire.models.h3.update.update_latents", side_effect=update),
                  patch("torch.cuda.current_stream", return_value=SimpleNamespace(synchronize=lambda: None))):
                warmup_updates(runtime, rows, observer)
            self.assertEqual(len(calls), 1)
            self.assertFalse(observer.warming_updates)
            self.assertEqual(manager.used["device"], 0)
            self.assertEqual(events[0][1]["prediction_dtype"], "float32")
        finally:
            manager.close()
