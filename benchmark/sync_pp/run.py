"""Independent native H3 synchronous PP benchmark. Run once per single-node allocation."""

import argparse
import json
import os
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

from .schedule import denoise, physical_batches


def execute(args, rows):
    # Set before importing vLLM so external model plugins cannot replace native H3.
    os.environ["VLLM_PLUGINS"] = ""
    import torch
    from vllm.config import LoadConfig, set_current_vllm_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.offloader.base import OffloadConfig
    from vllm_omni.diffusion.offloader.layerwise_backend import (
        disable_plan_encoder_layerwise_offload, enable_plan_encoder_layerwise_offload,
    )
    from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from vllm_omni.diffusion.worker.utils import StepRequestState

    from benchmark.video_production.workload import prompt_for, sampling_for

    from .h3 import H3Stages

    if torch.cuda.device_count() < len(args.layers):
        raise ValueError("Every pipeline stage needs one visible CUDA device")
    config = OmniDiffusionConfig.from_kwargs(
        model=str(args.model.resolve()), model_class_name="MiniMaxH3Pipeline", task_type="fl2va",
        trust_remote_code=True, enforce_eager=True, cache_backend="none",
        cache_config={"minimax_h3_adaln_cache": False, "minimax_h3_adaln_offload": False},
        diffusion_offload_config={"mode": "layer", "components": ["text_encoder"]},
        diffusion_attention_backend="FLASH_ATTN", step_execution=True, num_gpus=1,
    )
    job_start = time.perf_counter()
    with ExitStack() as stack:
        worker = DiffusionWorker(local_rank=0, rank=0, od_config=config, skip_load_model=True)
        stack.callback(worker.shutdown)
        stack.enter_context(set_current_vllm_config(worker.vllm_config))
        stack.enter_context(set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=config))
        stack.enter_context(torch.inference_mode())
        loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
        pipe = loader.load_model(load_device="cpu", device=worker.device)
        # Install only native Qwen hooks: enabling whole-pipeline offload would
        # move all unselected DiT blocks onto cuda:0 before PP placement.
        encoders = resolve_offload_plan(pipe, OffloadConfig.from_od_config(config)).encoders
        encoder = next(c for c in encoders if c.module is pipe.text_encoder)
        if not enable_plan_encoder_layerwise_offload(
            encoder, device=worker.device, stream=torch.cuda.Stream(), pin_memory=True
        ):
            raise RuntimeError("Native Qwen layer offload could not be enabled")
        stack.callback(disable_plan_encoder_layerwise_offload, pipe.text_encoder, restore_weights=False)
        pipe.video_vae.to(worker.device)
        pipe.audio_vae.to(worker.device)
        pipeline = H3Stages(pipe, args.layers, trace=args.profile)
        pipeline.synchronize()
        generation_start = time.perf_counter()
        dit_seconds = 0.0
        steps = 0
        decoded = []
        if args.profile:
            stack.enter_context(torch.cuda.profiler.profile())
        batches = []
        for index, batch in enumerate(physical_batches(rows, args.batch_size)):
            if len(batch) > 1 and not pipe._packed_batch_supported(pipe.transformer):
                raise ValueError("Attention backend cannot isolate requests in a physical batch")
            states = [
                pipe.prepare_encode(StepRequestState(row["id"], sampling_for(row), prompt_for(row)))
                for row in batch
            ]
            pipeline.synchronize()
            begin = time.perf_counter()
            def step_range(step):
                return torch.cuda.nvtx.range(f"sync_pp/step/{index}/{step}")

            with torch.cuda.nvtx.range(f"sync_pp/batch/{index}") if args.profile else nullcontext():
                pipeline.prepare_tail(states)
                steps += denoise(states, len(args.layers), pipeline.forward, pipeline.update,
                                 step_range=step_range if args.profile else None)
                pipeline.synchronize()
            pipeline.tail_states.clear()
            batches.append([state.request_id for state in states])
            dit_seconds += time.perf_counter() - begin
            for row, state in zip(batch, states, strict=True):
                video, audio = pipe.post_decode(state).output
                expected = (1, row["frames"], row["height"], row["width"], 3)
                if (tuple(video.shape) != expected or video.dtype != torch.uint8 or
                        audio is None or not audio.numel() or not torch.isfinite(audio).all().item()):
                    raise RuntimeError(f"Invalid decoded output for {state.request_id}")
                decoded.append(state.request_id)
                del video, audio
            del state, states
        pipeline.synchronize()
        end = time.perf_counter()
        if decoded != [r["id"] for r in rows] or steps != sum(r["steps"] for r in rows):
            raise RuntimeError("Executed requests or step counts differ from the workload")
        return dict(backend="h3-wan-style-pp", layers=args.layers, batch_size=args.batch_size,
                    physical_batches=batches, decoded_ids=decoded, executed_request_steps=steps,
                    dit_seconds=dit_seconds, generation_seconds=end - generation_start,
                    job_seconds=end - job_start, videos_per_hour=3600 * len(rows) / (end - generation_start),
                    peak_allocated_bytes=[torch.cuda.max_memory_allocated(d) for d in pipeline.devices])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 7, 6, 7, 6, 6, 6, 6])
    parser.add_argument("--batch-size", type=int, default=1, help="Maximum requests per physical DiT batch")
    parser.add_argument("--profile", action="store_true", help="Capture generation with CUDA profiler API and NVTX")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    from benchmark.video_production.workload import validate_workload, canonical_hash

    workload = json.loads(args.workload.read_bytes())
    validate_workload(workload)
    if args.batch_size < 1 or min(args.layers) < 1 or sum(args.layers) != 50:
        parser.error("Provide positive batch size and a positive partition of all 50 layers")
    if not 0 <= args.limit <= len(workload["requests"]):
        parser.error("--limit outside workload")
    if args.output.exists():
        parser.error("Output file already exists")
    if args.limit:
        workload["requests"] = workload["requests"][:args.limit]
    report = execute(args, workload["requests"])
    report["workload_sha256"] = canonical_hash(workload)
    report["model"] = str(args.model.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
