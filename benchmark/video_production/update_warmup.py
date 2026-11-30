"""Explicit, workload-shaped tail kernel warmup; included in full job timing."""

import torch

from .workload import make_image, sampling_for


def warmup_updates(runtime, rows, observer):
    tail = getattr(runtime.stage, "tail_updates", None)
    if tail is None or tail.config.update_kernel != "fused":
        return
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
        resolve_minimax_h3_shape,
    )

    from monowire.models.h3.update import check_status, update_latents

    unique = {}
    for row in rows:
        unique.setdefault((row["frames"], row["height"], row["width"]), row)
    observer.warming_updates = True
    try:
        with torch.inference_mode(), observer.span("warmup/fused_updates", category="load"):
            for row in unique.values():
                h, w, _, latent_t, audio_t = resolve_minimax_h3_shape(
                    "fl2va", sampling_for(row), make_image(row))
                anchors = (h // 32) * (w // 32)
                shapes = dict(video=((latent_t + 1) * anchors, 96), audio=(2 * audio_t, 32))
                # The native final heads preserve FP32 predictions (the DiT
                # hidden is BF16). Warm the actual pointer dtype specialization.
                size = sum(n * width * 12 + n * 8 for n, width in shapes.values()) + anchors * 96 * 4 + 4
                reservation = tail.manager.reserve_output(size)
                if reservation is None:
                    raise BufferError("Cannot reserve fused warmup working set")
                latents = predictions = static = result = None
                try:
                    latents, predictions, static = {}, {}, {}
                    for name, shape in shapes.items():
                        n, width = shape
                        count = anchors if name == "video" else 0
                        latents[name] = torch.zeros(shape, dtype=torch.float32, device=tail.device)
                        predictions[name] = torch.zeros(shape, dtype=torch.float32, device=tail.device)
                        mapping = torch.arange(n, device=tail.device, dtype=torch.long) - count
                        static[name] = dict(row_map=mapping,
                                            anchor=torch.zeros((count, width), dtype=torch.float32, device=tail.device)
                                            if count else None, locked=None)
                    schedule = {name: (.3, .7, .5) for name in shapes}
                    result = update_latents(latents, predictions, static, schedule, kernel="fused")
                    torch.cuda.current_stream(tail.device).synchronize()
                    check_status(result.status.cpu())
                    observer.emit("fused_warmup_variant", shapes=shapes, reserved_bytes=size,
                                  latent_dtype="float32", prediction_dtype="float32")
                finally:
                    torch.cuda.current_stream(tail.device).synchronize()
                    latents = predictions = static = result = mapping = None
                    tail.manager.discard_output(reservation)
    finally:
        observer.warming_updates = False
