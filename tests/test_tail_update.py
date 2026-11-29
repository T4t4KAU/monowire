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

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA and Triton")
    def test_fused_fp32_head_predictions_match_reference_multistep(self):
        torch.manual_seed(17)
        data, predictions, static = fixture("cuda")
        predictions = {k: torch.randn_like(v, dtype=torch.float32) for k, v in predictions.items()}
        reference = data
        for current, following in zip([1., .8, .6, .4, .2, 0.], [.8, .6, .4, .2, 0., 0.]):
            schedule = {name: (1-current, current, following) for name in data}
            expected = update_latents(reference, predictions, static, schedule)
            actual = update_latents(data, predictions, static, schedule, kernel="fused")
            for name in data:
                torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
            torch.testing.assert_close(actual.status, expected.status, rtol=0, atol=0)
            data = dict(video=actual.video, audio=actual.audio)
            reference = dict(video=expected.video, audio=expected.audio)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA and Triton")
    def test_fused_nonfinite_check_scope_matches_reference(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for name in ("video", "audio"):
                for value in (float("nan"), float("inf"), -float("inf")):
                    for selected in (False, True):
                        for field in ("latent", "velocity"):
                            with self.subTest(dtype=dtype, name=name, value=value,
                                              selected=selected, field=field):
                                data, predictions, static = fixture("cuda", dtype)
                                # A locked output must still check the pre-lock result.
                                static["audio"]["locked"] = torch.zeros(3, 32, device="cuda", dtype=dtype)
                                source = data if field == "latent" else predictions
                                source[name][0 if selected else 1, 0] = value
                                schedule = {key: (.3, .7, .2) for key in data}
                                expected = update_latents(data, predictions, static, schedule)
                                actual = update_latents(data, predictions, static, schedule, kernel="fused")
                                torch.testing.assert_close(actual.status, expected.status, rtol=0, atol=0)
                                for key in data:
                                    torch.testing.assert_close(getattr(actual, key), getattr(expected, key),
                                                               rtol=0, atol=0, equal_nan=True)
                                if selected:
                                    with self.assertRaises(ValueError):
                                        check_status(actual.status.cpu())
                                else:
                                    check_status(actual.status.cpu())

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA and Triton")
    def test_runtime_schedule_reuses_kernel_and_matches_each_step(self):
        from monowire.models.h3.update_triton import _update
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            torch.manual_seed(42)
            data, predictions, static = fixture("cuda", dtype)
            static["audio"]["locked"] = torch.randn(3, 32, device="cuda", dtype=dtype)
            values = [1., .93, .71, .41, .23, .11, 0.]
            reference = data
            baseline_compiles = None
            for step, current in enumerate(values):
                following = values[min(step + 1, len(values) - 1)]
                schedule = {name: (1 - current, current, following) for name in data}
                expected = update_latents(reference, predictions, static, schedule)
                actual = update_latents(data, predictions, static, schedule, kernel="fused")
                for name in data:
                    torch.testing.assert_close(getattr(actual, name), getattr(expected, name),
                                               rtol=0, atol=0)
                torch.testing.assert_close(actual.status, expected.status, rtol=0, atol=0)
                data = dict(video=actual.video, audio=actual.audio)
                reference = dict(video=expected.video, audio=expected.audio)
                if baseline_compiles is None:
                    baseline_compiles = len(_update.device_caches[torch.cuda.current_device()][0])
                self.assertEqual(len(_update.device_caches[torch.cuda.current_device()][0]), baseline_compiles,
                                 "Schedule value/zero flag caused another specialization")
            # Host sigma is nonzero although its FP32 representation is zero.
            schedule = {name: (.5, 1e-50, 0.) for name in data}
            expected = update_latents(data, predictions, static, schedule)
            actual = update_latents(data, predictions, static, schedule, kernel="fused")
            torch.testing.assert_close(actual.status, expected.status, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_reference_returns_before_prior_compute(self):
        args = fixture("cuda")
        schedule = {name: (.3, .7, .2) for name in args[0]}
        update_latents(*args, schedule)
        torch.cuda.synchronize()
        torch.cuda._sleep(500_000_000)
        event = torch.cuda.Event()
        event.record()
        result = update_latents(*args, schedule)
        self.assertFalse(event.query(), "Reference update synchronized preceding GPU work")
        check_status(result.status.cpu())
