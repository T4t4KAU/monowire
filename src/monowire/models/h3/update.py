"""Device-only H3 Euler update; status is consumed by a completion worker."""

import math
from dataclasses import dataclass

import torch


@dataclass
class UpdateResult:
    video: torch.Tensor
    audio: torch.Tensor
    status: torch.Tensor


def validate_schedule(schedule):
    for modality in ("video", "audio"):
        timestep, current, following = schedule[modality]
        if not all(math.isfinite(x) for x in (timestep, current, following)):
            raise ValueError("Update schedule must be finite")
        if not 0 <= timestep <= 1 or min(current, following) < 0:
            raise ValueError("Invalid timestep or sigma")
        if current == 0 and following != 0:
            raise ValueError("sigma_next must be 0 when sigma_curr is 0")


def _reference(rows, velocity, static, schedule):
    indices = static["indices"]
    state = rows.index_select(0, indices)
    prediction = velocity.float().index_select(0, indices)
    timestep, current, following = schedule
    # full launches device fill; tensor/new_tensor would upload CPU data and wait.
    cond_t = torch.full((), timestep, dtype=torch.float32, device=rows.device).to(rows.dtype)
    x0 = state + (1 - cond_t) * prediction
    if current == 0:
        updated = state
    else:
        dtype = torch.float32 if rows.dtype in (torch.float16, torch.bfloat16) else rows.dtype
        ratio = (torch.full((), following, dtype=dtype, device=rows.device)
                 / torch.full((), current, dtype=dtype, device=rows.device))
        updated = (ratio * state.to(dtype) + (1 - ratio) * x0.to(dtype)).to(rows.dtype)
    output = rows.clone()
    locked = static.get("locked")
    output.index_copy_(0, indices, updated if locked is None else locked)
    if static.get("anchor") is not None:
        output.index_copy_(0, static["anchor_indices"], static["anchor"])
    # Keep checks on the selected rows and pre-lock Euler result, as upstream does.
    checks = [(~torch.isfinite(tensor).all()).to(torch.int32)
              for tensor in (state, prediction, x0, updated)]
    return output, checks[0] | (checks[1] << 1) | (checks[2] << 2) | (checks[3] << 3)


def update_latents(latents, predictions, static, schedule, *, kernel="reference"):
    validate_schedule(schedule)
    for name in ("video", "audio"):
        if latents[name].shape != predictions[name].shape:
            raise ValueError(f"{name} prediction/latent shape mismatch")
        if not latents[name].is_floating_point() or not predictions[name].is_floating_point():
            raise ValueError("Euler requires floating point tensors")
    if kernel == "fused":
        from .update_triton import fused_update

        return fused_update(latents, predictions, static, schedule)
    if kernel != "reference":
        raise ValueError("Unknown update kernel")
    video, video_status = _reference(
        latents["video"], predictions["video"], static["video"], schedule["video"]
    )
    audio, audio_status = _reference(
        latents["audio"], predictions["audio"], static["audio"], schedule["audio"]
    )
    return UpdateResult(video, audio, video_status | (audio_status << 4))


def check_status(status):
    """Only call on CPU data in the background completion path."""
    if status.device.type != "cpu":
        raise RuntimeError("Status must be copied to CPU before validation")
    value = int(status)
    if value:
        names = [
            f"{modality}.{name}"
            for modality in ("video", "audio")
            for name in ("state", "velocity", "x0", "output")
        ]
        raise ValueError(
            "Non-finite update: "
            + ", ".join(name for index, name in enumerate(names) if value & (1 << index))
        )
