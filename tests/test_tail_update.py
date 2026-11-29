import importlib.util
import unittest
from pathlib import Path

import torch

from monowire.models.h3.update import check_status, update_latents

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "native_euler",
    ROOT
    / "third_party/vllm-omni/vllm_omni/diffusion/models/minimax_h3/scheduling_minimax_h3_euler_ancestral.py",
)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def fixture(device="cpu", dtype=torch.float32):
    latents, predictions, static = {}, {}, {}
    for name, width in (("video", 96), ("audio", 32)):
        latents[name] = torch.randn(5, width, device=device, dtype=dtype)
        predictions[name] = torch.randn(5, width, device=device, dtype=torch.bfloat16)
        static[name] = dict(
            indices=torch.tensor([0, 2, 4], device=device),
            anchor_indices=torch.tensor([1, 3], device=device),
            row_map=torch.tensor([0, -1, 1, -2, 2], device=device),
            anchor=torch.randn(2, width, device=device, dtype=dtype),
            locked=None,
        )
    return latents, predictions, static


class UpdateTests(unittest.TestCase):
    def compare(self, device, kernel):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for current, following in ((1.0, 0.6), (0.6, 0.0), (0.0, 0.0)):
                data, predictions, static = fixture(device, dtype)
                static["audio"]["locked"] = torch.randn(3, 32, device=device, dtype=dtype)
                schedule = {name: (1 - current, current, following) for name in data}
                result = update_latents(data, predictions, static, schedule, kernel=kernel)
                for name, actual in (("video", result.video), ("audio", result.audio)):
                    meta = static[name]
                    indices = meta["indices"]
                    selected = data[name][indices]
                    x0 = native.minimax_h3_rf_v_to_x0(
                        selected,
                        predictions[name].float()[indices],
                        torch.tensor(1 - current, device=device),
                    )
                    expected = data[name].clone()
                    updated = native.minimax_h3_euler_eta0_step(
                        selected, x0, sigma_curr=current, sigma_next=following
                    )
                    expected[indices] = updated if meta["locked"] is None else meta["locked"]
                    expected[meta["anchor_indices"]] = meta["anchor"]
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                check_status(result.status.cpu())

    def test_reference_matches_native_rounding_and_anchors(self):
        self.compare("cpu", "reference")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA and Triton")
    def test_fused_matches_native(self):
        self.compare("cuda", "fused")

    def test_checks_selected_rows_and_pre_lock_outputs(self):
        data, predictions, static = fixture()
        schedule = {name: (0.0, 1.0, 0.5) for name in data}
        predictions["video"][1] = float("nan")  # condition rows aren't checked upstream
        check_status(update_latents(data, predictions, static, schedule).status)
        predictions["audio"][0] = float("inf")
        static["audio"]["locked"] = torch.zeros(3, 32)
        with self.assertRaisesRegex(ValueError, "audio.velocity"):
            check_status(update_latents(data, predictions, static, schedule).status)

    def test_invalid_schedule(self):
        args = fixture()
        with self.assertRaises(ValueError):
            update_latents(*args, {name: (0.2, 0.0, 1.0) for name in args[0]})
