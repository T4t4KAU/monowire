"""One launch over ragged video/audio domains, without gathering updated rows."""

import torch
import triton
import triton.language as tl

from .update import UpdateResult


@triton.jit
def _finite(x):
    return (x == x) & (tl.abs(x) != float("inf"))


@triton.jit
def _branch(
    X,
    V,
    MAP,
    ANCHOR,
    LOCK,
    OUT,
    STATUS,
    pid,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    T,
    CURRENT,
    NEXT,
    ZERO,
    SHIFT: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
    HAS_LOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    row = offsets // WIDTH
    column = offsets % WIDTH
    mapping = tl.load(MAP + row, valid, other=-1)
    selected = valid & (mapping >= 0)
    dtype: tl.constexpr = X.dtype.element_ty
    original = tl.load(X + offsets, valid, other=0)
    velocity = tl.load(V + offsets, selected, other=0).to(tl.float32)
    # Explicit casts reproduce eager's timestep rounding before promotion.
    cond_t = T.to(tl.float32).to(dtype)
    sigma_t = (1.0 - cond_t.to(tl.float32)).to(dtype)
    x0 = original.to(tl.float32) + sigma_t.to(tl.float32) * velocity
    if ZERO:
        updated = original
    else:
        ratio = tl.div_rn(NEXT.to(tl.float32), CURRENT.to(tl.float32))
        updated = (ratio * original.to(tl.float32) + (1.0 - ratio) * x0).to(dtype)
    flags = tl.where(selected & ~_finite(original.to(tl.float32)), 1, 0)
    flags |= tl.where(selected & ~_finite(velocity), 2, 0)
    flags |= tl.where(selected & ~_finite(x0), 4, 0)
    flags |= tl.where(selected & ~_finite(updated.to(tl.float32)), 8, 0)
    bits = tl.max(flags & 1, 0) | tl.max(flags & 2, 0)
    bits |= tl.max(flags & 4, 0) | tl.max(flags & 8, 0)
    tl.atomic_or(STATUS, bits << SHIFT, sem="relaxed")
    result = tl.where(selected, updated, original)
    if HAS_LOCK:
        locked = tl.load(LOCK + mapping * WIDTH + column, selected, other=0)
        result = tl.where(selected, locked, result)
    if HAS_ANCHOR:
        anchor = tl.load(ANCHOR + (-mapping - 1) * WIDTH + column, valid & (mapping < 0), other=0)
        result = tl.where(mapping < 0, anchor, result)
    tl.store(OUT + offsets, result, valid)


@triton.jit(do_not_specialize=["VT", "VC", "VS", "AT", "AC", "AS", "VZERO", "AZERO"])
def _update(
    VX,
    VV,
    VM,
    VA,
    VL,
    VO,
    AX,
    AV,
    AM,
    AA,
    AL,
    AO,
    STATUS,
    VN: tl.constexpr,
    VW: tl.constexpr,
    AN: tl.constexpr,
    AW: tl.constexpr,
    VT,
    VC,
    VS,
    AT,
    AC,
    AS,
    VZERO,
    AZERO,
    VANCHOR: tl.constexpr,
    VLOCK: tl.constexpr,
    AANCHOR: tl.constexpr,
    ALOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    video_blocks: tl.constexpr = triton.cdiv(VN, BLOCK)
    if pid < video_blocks:
        _branch(VX, VV, VM, VA, VL, VO, STATUS, pid, VN, VW, VT, VC, VS, VZERO,
                0, VANCHOR, VLOCK, BLOCK)
    else:
        _branch(
            AX,
            AV,
            AM,
            AA,
            AL,
            AO,
            STATUS,
            pid - video_blocks,
            AN,
            AW,
            AT,
            AC,
            AS,
            AZERO,
            4,
            AANCHOR,
            ALOCK,
            BLOCK,
        )


def fused_update(latents, predictions, static, schedule):
    args, shapes, schedules, flags, outputs = [], [], [], [], []
    for name in ("video", "audio"):
        rows, velocity, metadata = latents[name], predictions[name], static[name]
        if not rows.is_cuda or rows.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Fused H3 update requires CUDA FP32/FP16/BF16")
        if not rows.is_contiguous() or not velocity.is_contiguous():
            raise ValueError("Fused update requires contiguous rows and predictions")
        output = torch.empty_like(rows)
        anchor, locked = metadata.get("anchor"), metadata.get("locked")
        args.extend(
            [
                rows,
                velocity,
                metadata["row_map"],
                rows if anchor is None else anchor,
                rows if locked is None else locked,
                output,
            ]
        )
        shapes.extend([rows.numel(), rows.shape[1]])
        schedules.extend(float(value) for value in schedule[name])
        flags.extend([anchor is not None, locked is not None])
        outputs.append(output)
    status = torch.zeros((), dtype=torch.int32, device=latents["video"].device)
    blocks = sum(triton.cdiv(latents[name].numel(), 256) for name in ("video", "audio"))
    # Preserve the Python schedule's zero test even if a nonzero sigma rounds
    # to zero in FP32. Neither the values nor these flags specialize the kernel.
    zeros = [schedule[name][1] == 0 for name in ("video", "audio")]
    _update[(blocks,)](*args, status, *shapes, *schedules, *zeros, *flags, 256,
                      enable_fp_fusion=False)
    return UpdateResult(*outputs, status)
