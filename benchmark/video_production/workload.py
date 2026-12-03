"""CPU-only workload specification. Images are generated lazily in memory."""

import hashlib
import json
import random
import os
from pathlib import Path
from collections import Counter

TEMPLATES = (
    "Slowly pan across the reference scene.",
    "Move the camera gently toward the main subject.",
    "Pull the camera back to reveal the surroundings.",
    "Show a gradual change from morning to afternoon light.",
    "Orbit the central subject with a smooth camera movement.",
    "Keep the camera still and add subtle environmental motion.",
    "Track the subject from left to right.",
    "Tilt the camera upward while preserving the scene.",
    "Show the scene under soft moving shadows.",
    "Create a gentle cinematic reveal of the subject.",
    "Shift focus from the foreground to the background.",
    "Use a slow overhead camera movement.",
    "Animate the scene with a light breeze.",
    "Move through the scene at a steady pace.",
    "Show a gradual transition to warm evening light.",
    "Keep the composition stable with restrained natural motion.",
)
DETAILS = (
    "Preserve the subject's appearance and the original spatial arrangement.",
    "Keep motion smooth and continuous throughout the shot.",
    "Maintain consistent colors, textures, and perspective.",
    "Use soft natural lighting with gradual changes in shadow.",
    "Avoid sudden cuts and keep foreground and background coherent.",
    "Include small changes in reflections and atmospheric detail.",
    "Keep the camera trajectory continuous and the horizon stable.",
    "Let secondary elements move gently without obscuring the subject.",
)
IMAGE_SIZES = ((640, 360), (1280, 720), (1920, 1080), (768, 1024))
TEXT_WORD_TARGETS = (128, 512, 1536)


def synthetic_prompt(template, image_id, text_class):
    """Word budgets are reproducible; actual tokenizer lengths are measured at runtime."""
    words = f"{TEMPLATES[template]} Reference scene identifier: {image_id:04d}.".split()
    detail = 0
    while len(words) < TEXT_WORD_TARGETS[text_class]:
        words.extend(DETAILS[detail % len(DETAILS)].split())
        detail += 1
    return " ".join(words[: TEXT_WORD_TARGETS[text_class]]).rstrip(".,;:") + "."


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_workload(
    *,
    images=64,
    templates_per_image=8,
    candidates=4,
    seed=42,
    frames=(124, 175, 243),
    height=384,
    width=672,
    steps=20,
):
    if min(images, templates_per_image, candidates, steps) < 1:
        raise ValueError("Counts and steps must be positive")
    if templates_per_image > len(TEMPLATES):
        raise ValueError("At most 16 templates per image")
    # Single-pass FL2VA, native 17n+5 frame grid. Never silently align a requested shape.
    if len(frames) != 3 or any(f < 124 or f > 243 or f % 17 != 5 for f in frames):
        raise ValueError("Use three aligned single-pass frame counts in [124, 243]")
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("Canvas dimensions must be positive multiples of 32")
    targets = images * templates_per_image
    short = targets // 2
    medium = round(targets * 0.3)
    length_classes = [0] * short + [1] * medium + [2] * (targets - short - medium)
    random.Random(seed + 1).shuffle(length_classes)
    requests = []
    for image_id in range(images):
        for slot in range(templates_per_image):
            template = (image_id * 3 + slot) % len(TEMPLATES)
            target = image_id * templates_per_image + slot
            text_class = (image_id + slot) % 3
            prompt = synthetic_prompt(template, image_id, text_class)
            length_class = length_classes[target]
            for candidate in range(candidates):
                requests.append(
                    dict(
                        id=f"r{target * candidates + candidate:06d}",
                        target_id=f"t{target:05d}",
                        candidate=candidate,
                        image_id=image_id,
                        image_size=list(IMAGE_SIZES[image_id % len(IMAGE_SIZES)]),
                        template_id=template,
                        prompt=prompt,
                        text_class=("short", "medium", "long")[text_class],
                        length_class=("short", "medium", "long")[length_class],
                        frames=frames[length_class],
                        height=height,
                        width=width,
                        steps=steps,
                        seed=seed + target * candidates + candidate,
                    )
                )
    random.Random(seed).shuffle(requests)
    result = dict(
        schema=1,
        scope="synthetic-image-and-text/full-generation",
        image_recipe="rgb-gradients-checker-v1",
        seed=seed,
        requests=requests,
    )
    validate_workload(result)
    return result


def validate_workload(workload):
    if workload.get("schema") != 1 or workload.get("image_recipe") not in ("rgb-gradients-checker-v1", "reference-png-v1"):
        raise ValueError("Unsupported workload schema/image recipe")
    requests = workload["requests"]
    if not requests or len({r["id"] for r in requests}) != len(requests):
        raise ValueError("Requests must be nonempty with unique IDs")
    seeds = set()
    targets = {}
    for r in requests:
        if r["seed"] in seeds:
            raise ValueError("Candidate seeds must be distinct")
        seeds.add(r["seed"])
        signature = tuple(
            r[k] for k in ("prompt", "image_id", "frames", "height", "width", "steps")
        )
        if targets.setdefault(r["target_id"], signature) != signature:
            raise ValueError("Candidates of one target must have identical input/specification")
        if r["frames"] % 17 != 5 or not 124 <= r["frames"] <= 243:
            raise ValueError("Unsupported single-pass frame count")
        if r["steps"] < 1 or min(r["height"], r["width"]) <= 0:
            raise ValueError("Invalid steps/canvas")
        if r["height"] % 32 or r["width"] % 32:
            raise ValueError("Canvas must be aligned to 32 pixels")
        if not r["prompt"] or len(r["image_size"]) != 2 or min(r["image_size"]) < 1:
            raise ValueError("Invalid prompt/image dimensions")


def workload_summary(workload):
    rows = workload["requests"]
    return dict(
        requests=len(rows),
        targets=len({r["target_id"] for r in rows}),
        images=len({r["image_id"] for r in rows}),
        templates=len({r["template_id"] for r in rows}),
        frames=dict(Counter(str(r["frames"]) for r in rows)),
        text_classes=dict(Counter(r["text_class"] for r in rows)),
        submission_order_sha256=canonical_hash([r["id"] for r in rows]),
        adjacent_frame_changes=sum(a["frames"] != b["frames"] for a, b in zip(rows, rows[1:])),
        adjacent_text_class_changes=sum(
            a["text_class"] != b["text_class"] for a, b in zip(rows, rows[1:])
        ),
        prompt_words=dict(Counter(str(len(r["prompt"].split())) for r in rows)),
        image_sizes=dict(Counter(f"{r['image_size'][0]}x{r['image_size'][1]}" for r in rows)),
        sha256=canonical_hash(workload),
    )


def make_image(row):
    from PIL import Image, ImageOps

    if "reference_png" in row:
        root = Path(os.environ["MONOWIRE_IMAGE_ROOT"])
        with Image.open(root / row["reference_png"]) as image:
            return ImageOps.fit(image.convert("RGB"), tuple(row["image_size"]),
                                method=Image.Resampling.LANCZOS)

    import numpy as np

    width, height = row["image_size"]
    index = row["image_id"]
    x = np.arange(width, dtype=np.uint32)[None, :]
    y = np.arange(height, dtype=np.uint32)[:, None]
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = (x + 17 * index) % 256
    pixels[:, :, 1] = (y + 29 * index) % 256
    pixels[:, :, 2] = ((x // 32 + y // 32 + index) % 2) * 160 + index % 96
    return Image.fromarray(pixels)


def prompt_for(row):
    return {"prompt": row["prompt"], "multi_modal_data": {"image": make_image(row)}}


def sampling_for(row):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    return OmniDiffusionSamplingParams(
        height=row["height"],
        width=row["width"],
        num_frames=row["frames"],
        num_inference_steps=row["steps"],
        seed=row["seed"],
        num_outputs_per_prompt=1,
        extra_args={"sampler": "euler", "aspect_ratio": "16:9", "preencode_mp4": False},
    )
