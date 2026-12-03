"""Native vLLM-Omni StepScheduler + DiffusionWorker, including encoder/decoder.

Only input materialization, instrumentation, and the output sink are adapted.
Batch admission, denoising, offload, and native parallel kernels are unchanged.
"""

import os

from .workload import prompt_for, sampling_for


def run(rows, options, observer):
    import torch
    from vllm.config import set_current_vllm_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.sched import StepScheduler
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    by_id = {r["id"]: r for r in rows}
    selective = options.omni_cpu_offload and getattr(options, "omni_offload_policy", "legacy") == "text-encoder"
    offload = {"mode": "module", "components": ["text_encoder"]} if selective else None
    config = OmniDiffusionConfig.from_kwargs(
        model=options.model,
        model_class_name="MiniMaxH3Pipeline",
        trust_remote_code=True,
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=options.tp,
            ulysses_degree=options.sp,
            ring_degree=1,
            text_encoder_tp_size=getattr(options, "text_encoder_tp", 1),
            vae_patch_parallel_size=getattr(options, "vae_patch_parallel", 1),
            vae_parallel_mode="tile",
        ),
        vae_use_tiling=getattr(options, "vae_use_tiling", False),
        enforce_eager=True,
        cache_backend="none",
        step_execution=True,
        max_num_seqs=options.omni_batch,
        enable_cpu_offload=options.omni_cpu_offload and not selective,
        diffusion_offload_config=offload,
        diffusion_attention_backend="FLASH_ATTN",
        model_loaded={"text_encoder": True, "vae_encoder": True, "vae_decoder": True},
    )
    worker = None
    try:
        with observer.span("load/worker_and_models", category="load"):
            worker = DiffusionWorker(
                local_rank=int(os.environ["LOCAL_RANK"]),
                rank=int(os.environ["RANK"]),
                od_config=config,
                distributed_init_method="env://",
            )
        pipeline = worker.model_runner.pipeline
        if "monowire" in type(pipeline).__module__:
            raise RuntimeError("Baseline accidentally loaded the MonoWire plugin")
        observer.emit("native_pipeline", module=type(pipeline).__module__,
                      offload_policy=offload or ("legacy" if options.omni_cpu_offload else "none"))
        verify_residency = os.environ.get("MONOWIRE_VERIFY_OMNI_RESIDENCY") == "1" and (selective or not options.omni_cpu_offload)
        def model_storage():
            return dict(weights=list(pipeline.parameters()), buffers=list(pipeline.buffers()))

        observer.storage("model_weights", roots_factory=model_storage)
        original_prepare = pipeline.prepare_encode
        original_decode = pipeline.post_decode

        def prepare(state, **kwargs):
            # All job metadata is visible to the native scheduler. Large image
            # objects are constructed only when an admitted request is encoded.
            state.prompt = prompt_for(by_id[state.request_id])
            result = original_prepare(state, **kwargs)
            observer.emit(
                "prepared", request_id=state.request_id, latent_shape=list(result.latents.shape)
            )
            return result

        def decode(state, **kwargs):
            nonlocal verify_residency
            with observer.span("decode_request", request_id=state.request_id):
                result = original_decode(state, **kwargs)
                if result.error:
                    raise RuntimeError(result.error)
                if verify_residency:
                    placement = {}
                    resident = ("transformer", "video_vae", "audio_vae")
                    if not options.omni_cpu_offload:
                        resident += ("text_encoder",)
                    for name in resident:
                        sizes = {}
                        for param in getattr(pipeline, name).parameters():
                            dev = param.device.type
                            sizes[dev] = sizes.get(dev, 0) + param.numel() * param.element_size()
                        placement[name] = sizes
                    observer.emit("post_decode_parameter_bytes", components=placement)
                    if any(not p.get("cuda") or sum(p.values()) != p["cuda"] for p in placement.values()):
                        raise RuntimeError(f"Unexpected post-decode weight placement: {placement}")
                    verify_residency = False
                if pipeline._is_output_owner_rank():
                    result.output = observer.consume(
                        state.request_id, result.output, by_id[state.request_id]
                    )
                else:
                    # Native model-level offload returns meta placeholders on
                    # non-owner ranks. Never materialize or finite-check them.
                    result.output = dict(id=state.request_id, output_owner=False)
                    observer.emit("decoded_nonowner", request_id=state.request_id)
                result.post_process_func = None
                result.video_output_index = None
                return result

        pipeline.prepare_encode, pipeline.post_decode = prepare, decode
        completed = set()
        iterations = 0
        with (
            torch.inference_mode(),
            set_current_vllm_config(worker.vllm_config),
            set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=config),
        ):
            scheduler = StepScheduler()
            scheduler.initialize(config)
            for row in rows:
                scheduler.add_request(
                    OmniDiffusionRequest(
                        request_id=row["id"],
                        prompt={"prompt": row["prompt"]},
                        sampling_params=sampling_for(row),
                    )
                )
            while len(completed) != len(rows):
                with observer.span("native_schedule", category="scheduler"):
                    scheduled = scheduler.schedule()
                ids = scheduled.scheduled_request_ids
                if not ids:
                    raise RuntimeError("Native scheduler made no progress")
                observer.emit(
                    "omni_batch",
                    ids=ids,
                    batch=len(ids),
                    frames=[by_id[key]["frames"] for key in ids],
                )
                result = worker.execute_stepwise(scheduled)
                for key in ids:
                    item = result.get_request_output(key)
                    if item is None or (item.result is not None and item.result.error):
                        raise RuntimeError(f"Native request {key} failed: {item}")
                finished = scheduler.update_from_output(scheduled, result)
                if not finished <= by_id.keys() or finished & completed:
                    raise RuntimeError("Duplicate or unknown native completion")
                for key in finished:
                    scheduler.pop_request_state(key)
                completed.update(finished)
                # The next native schedule also releases finished IDs. Releasing
                # now keeps the final batch from retaining latents until shutdown.
                worker.model_runner.release_step_requests(list(finished))
                iterations += 1
                if iterations % 32 == 1:
                    observer.emit(
                        "queue",
                        active=len(scheduler._running),
                        pending=len(scheduler._waiting),
                        completed=len(completed),
                    )
                    observer.storage(
                        "native_request_states", states=worker.model_runner.state_cache,
                        scheduler=scheduler, roots_factory=model_storage,
                    )
                del result
            torch.cuda.synchronize()
        if completed != by_id.keys() or (
            pipeline._is_output_owner_rank() and observer.completed != by_id.keys()
        ):
            raise RuntimeError("Native output validation incomplete")
        return dict(
            completed=len(completed),
            iterations=iterations,
            architecture="native StepScheduler+DiffusionWorker, integrated codecs",
            pipeline_module=type(pipeline).__module__,
        )
    finally:
        if worker is not None:
            worker.shutdown()
