"""Bulk static H3 condition encoding. Each input is identified only by its condition ID."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

H3_FPS = 24


def sampling_params(spec):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    return OmniDiffusionSamplingParams(
        height=spec["height"],
        width=spec["width"],
        fps=H3_FPS,
        num_frames=spec["frames"],
        num_inference_steps=spec["steps"],
        seed=spec["seed"],
        num_outputs_per_prompt=1,
        extra_args={
            "task": spec["task"],
            "sampler": "euler",
            "long_video_mode": "full",
            "aspect_ratio": "16:9",
            "preencode_mp4": True,
        },
    )


def condition_params(condition, overrides):
    from vllm_omni.diffusion.models.minimax_h3.time_request import minimax_h3_align_frame_count

    if condition.get("fps", H3_FPS) != H3_FPS:
        raise ValueError(
            f"H3 requires 24 fps, got {condition['fps']!r} for {condition.get('condition_id')}"
        )
    frames = condition.get("frames")
    if frames is None:
        frames = round(condition["duration_seconds"] * H3_FPS)
    settings = dict(
        task=condition.get("task_hint", "ref2va"),
        height=condition["height"],
        width=condition["width"],
        frames=frames,
        steps=condition.get("num_inference_steps", 8),
    )
    settings.update(overrides)
    # Match resolve_minimax_h3_shape for explicit H3 canvases, including overrides.
    for axis in ("width", "height"):
        settings[axis] = int(settings[axis]) // 32 * 32
        if settings[axis] <= 0:
            raise ValueError(f"H3 {axis} must cover at least 32 pixels")
    settings["frames"] = minimax_h3_align_frame_count(settings["frames"])
    return settings


def _prompt(asset_root, condition):
    media = {}
    for ref in condition.get("reference_assets", []):
        uri = asset_root / ref["uri"]
        kind = ref.get("type") or (
            "video" if uri.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"} else "image"
        )
        if kind not in {"image", "video"} or not uri.is_file():
            raise ValueError(f"Invalid {kind} asset {uri}")
        value = str(uri)
        if kind == "image" and condition.get("image_size"):
            from PIL import Image, ImageOps

            with Image.open(uri) as img:
                value = ImageOps.fit(
                    img.convert("RGB"),
                    tuple(condition["image_size"]),
                    method=Image.Resampling.LANCZOS,
                )
        media.setdefault(kind, []).append(value)
    return {"prompt": condition["prompt"], "multi_modal_data": media}


def encode_conditions(engine, conditions, *, asset_root, sampling, work_dir, on_condition):
    """Collective stage one. Rank zero receives one CPU result per supplied condition.

    Spool the prepared Qwen inputs and VAE results between the two passes so ranks
    shared by the codecs and Qwen only need one set of model weights at a time.
    """
    keys = list(conditions) if engine.is_ingress else []
    settings = engine._leader(
        lambda: {key: condition_params(conditions[key], sampling) for key in keys}
    )
    count = [len(keys)]
    dist.broadcast_object_list(count, src=0, group=engine.cpu_group)
    batches = range(0, count[0], 16)

    def prepare(start):
        prepared, inputs, tags = [], [], []
        for key in keys[start : start + 16]:
            row = conditions[key]
            params = sampling_params(dict(settings[key], seed=0))
            p, i, t = engine._prepare([_prompt(asset_root, row)], params)
            prepared.extend(p)
            inputs.extend(i)
            tags.extend(t)
        return prepared, inputs, tags

    with ExitStack() as stack:
        scratch = engine._leader(
            lambda: Path(stack.enter_context(TemporaryDirectory(dir=work_dir)))
        )

        def encode_media_batch(start):
            batch = engine._leader(lambda: prepare(start))
            prepared, inputs, tags = batch if engine.is_ingress else (None, None, None)
            media = engine._media_phase(prepared)
            engine._leader(lambda: torch.save((inputs, tags, media), scratch / str(start)))

        def encode_text_batch(start):
            data = engine._leader(
                lambda: torch.load(scratch / str(start), map_location="cpu", weights_only=False)
            )
            inputs, tags, media = data if engine.is_ingress else (None, None, None)
            lengths = [[len(ids) for ids, _ in inputs] if engine.is_ingress else None]
            dist.broadcast_object_list(lengths, src=0, group=engine.cpu_group)
            states = engine._encode_text(inputs, lengths[0])

            def publish():
                for cid, length, hidden, tag, encoded in zip(
                    keys[start : start + 16], lengths[0], states, tags, media, strict=True
                ):
                    on_condition(cid, length, engine._conditioning_payload(hidden, tag, encoded))
                (scratch / str(start)).unlink()

            engine._leader(publish)

        for encode_batch in (encode_media_batch, encode_text_batch):
            with engine._encoder_session():
                for start in batches:
                    encode_batch(start)
