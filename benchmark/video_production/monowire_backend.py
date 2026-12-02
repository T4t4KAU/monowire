"""Benchmark-only finite-job adapter: heterogeneous sampling and discard-after-decode.

Uses existing phased codecs and continuous scheduler. No condition deduplication,
Batch Tree, Host spill, or new production scheduling mechanism is introduced.
"""

import asyncio

from .workload import prompt_for, sampling_for


def run(rows, options, observer):
    from monowire import CacheConfig, ContinuousConfig, PipelineTopology
    from monowire.continuous_engine import ContinuousEngine
    from monowire.models.h3.phased import PhasedH3Engine
    from monowire.models.h3.runtime import H3Runtime, dit_startup
    from monowire.models.h3.validation import validate_runtime

    validate_runtime(options.world_size)

    class ExperimentEngine(PhasedH3Engine):
        def _prepare(self, descriptors, sampling):
            from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
            from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
                prepare_encoder_inputs,
            )
            from vllm_omni.model_executor.models.minimax_h3.preprocessing import (
                build_minimax_h3_presentation,
            )

            tokenizer = Qwen2TokenizerFast.from_pretrained(
                self.model, subfolder="tokenizer", local_files_only=True
            )
            processor = Qwen3VLProcessor.from_pretrained(
                self.model, subfolder="processor", local_files_only=True
            )
            prepared, inputs, tags = [], [], []
            self._window_slices = []
            with observer.span("prepare_job", category="prepare"):
                for index in descriptors:
                    row = rows[index]
                    item = prepare_encoder_inputs(prompt_for(row), sampling_for(row))
                    if item.media.task != "fl2va":
                        raise ValueError("This workload requires first-frame FL2VA")
                    if (item.media.num_frames, item.media.height, item.media.width) != (
                        row["frames"],
                        row["height"],
                        row["width"],
                    ):
                        raise ValueError("Native preprocessing changed the requested output shape")
                    kwargs = {}
                    if item.images:
                        vision = processor.image_processor(images=item.images, return_tensors="pt")
                        kwargs.update(
                            pixel_values=vision["pixel_values"],
                            image_grid_thw=vision["image_grid_thw"],
                        )
                    ids, token_tags = build_minimax_h3_presentation(
                        tokenizer,
                        prompt=item.prompt,
                        task=item.media.task,
                        condition_labels=item.condition_labels,
                        image_grid_thw=kwargs.get("image_grid_thw"),
                        video_grid_thw=None,
                        video_timestamps=item.video_timestamps,
                        merge_size=int(processor.image_processor.merge_size),
                    )
                    observer.emit(
                        "encoded_input_spec",
                        request_id=row["id"],
                        ordinal=index,
                        presentation_tokens=len(ids),
                        text_tokens=len(tokenizer.encode(row["prompt"])),
                        processed_images=[list(image.size) for image in item.images],
                        frames=item.media.num_frames,
                    )
                    self._window_slices.append((len(inputs), len(inputs) + 1))
                    prepared.append(item)
                    inputs.append((ids, kwargs))
                    tags.append(token_tags.cpu())
            observer.storage("prepared_job", prepared=prepared, inputs=inputs, tags=tags)
            return prepared, inputs, tags

        def _phase(self, name, operation, **kwargs):
            with observer.span("phase/" + name):
                observer.memory(name + "_start")
                result = super()._phase(name, operation, **kwargs)
                observer.storage(name + "_result", result=result)
                observer.memory(name + "_end")
                return result

        def _make_worker(self):
            with observer.span("load/worker", category="load"):
                super()._make_worker()

        def _mark(self, name, **values):
            # Avoid retaining a job-sized duplicate event list in the benchmark.
            observer.emit("monowire_timeline", name=name, values=values)

        def _denoise(self, encoded, sampling, *, on_output=None):
            from vllm.config import LoadConfig
            from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

            runtime = engine = None
            try:
                with observer.span("load/dit", category="load"):
                    with dit_startup(self.worker, "model loading"):
                        loader = DiffusersPipelineLoader(LoadConfig(), od_config=self.worker.od_config)
                        self.worker.model_runner.pipeline = loader.load_model(
                            load_device="cpu", device=self.worker.device
                        )
                    runtime = H3Runtime(self.worker, self.config)
                    with dit_startup(self.worker, "kernel warmup"):
                        if getattr(options, "warmup_updates", False):
                            from .update_warmup import warmup_updates

                            warmup_updates(runtime, rows, observer)
                observer.storage(
                    "dit_weights",
                    roots_factory=lambda: dict(weights=list(runtime.pipeline.transformer.parameters()),
                                               buffers=list(runtime.pipeline.transformer.buffers())),
                    encoded=encoded,
                )
                engine = ContinuousEngine(runtime, self.config)
                events = 0

                def observe(event):
                    nonlocal events
                    events += 1
                    observer.emit("monowire_scheduler", values=event)
                    scheduler = engine._scheduler
                    if scheduler is not None and events % 64 == 1:
                        observer.emit(
                            "queue",
                            active=len(scheduler.active),
                            pending=len(scheduler.pending),
                            ready=sum(len(v) for v in scheduler.ready.values()),
                            inflight=len(scheduler.tasks),
                            accounted_resident_bytes=scheduler.resident_bytes,
                            byte_accounting_enabled=self.config.memory_limits is not None,
                        )
                        observer.storage(
                            "scheduler",
                            active=scheduler.active,
                            ready=scheduler.ready,
                            ingress=scheduler.ingress,
                        )

                engine.on_event = observe
                runtime.on_stage_event = lambda event: observer.emit("monowire_stage", values=event)

                async def source():
                    async for index, prompt in self._dit_inputs(encoded):
                        yield str(index), prompt, sampling_for(rows[index])

                async def collect():
                    outputs = []
                    async for output in engine.stream(source()):
                        if output.error is not None:
                            raise RuntimeError(f"Request {output.request_id}: {output.error}")
                        if self._replica_call is None:
                            outputs.append(output)
                        else:
                            await self._publish_replica_output(output)
                        if observer.diagnostic:
                            scheduler = engine._scheduler
                            observer.storage(
                                "job_cpu_residency", encoded_inputs=encoded, completed_outputs=outputs,
                                active=getattr(scheduler, "active", None),
                                pending=getattr(scheduler, "pending", None),
                                ingress=getattr(scheduler, "ingress", None),
                            )
                    return outputs

                return asyncio.run(collect())
            finally:
                try:
                    if runtime is not None:
                        runtime.close(shutdown_worker=False)
                finally:
                    self.worker.model_runner.pipeline = None

        def _load_decoder(self):
            with observer.span("load/decoder", category="load"):
                return super()._load_decoder()

        def _decode(self, outputs, sampling, *, decoder=None):
            if not outputs:
                return outputs
            owned = decoder is None
            if owned:
                decoder = self._load_decoder()
            try:
                for item in outputs:
                    if item.error is not None:
                        raise RuntimeError(item.error)
                    row = rows[int(item.request_id)]
                    with observer.span("decode_request", request_id=row["id"]):
                        # Decode the full video, then discard it before collective result gathering.
                        super()._decode([item], sampling_for(row), decoder=decoder)
                        summary = observer.consume(row["id"], item.output.output, row)
                        item.output.output = summary
                        item.output.post_process_func = None
                        item.output.video_output_index = None
                return outputs
            finally:
                if owned:
                    del decoder

    from monowire.update_config import update_options

    engine = ExperimentEngine(
        options.model,
        pp_size=options.world_size,
        config=ContinuousConfig(
            max_active_requests=options.active,
            microbatch_size=options.monowire_batch,
            downstream_batch_size=options.monowire_batch,
            queue_policy=options.queue_policy,
            cost_bucket_ms=getattr(options, "cost_bucket_ms", 0),
            **update_options(options),
        ),
        cache=CacheConfig(policy="none"),
        topology=PipelineTopology(tuple(options.layers), buffer_size=getattr(options, "buffer_size", 2),
                                  receive_prefetch=options.receive_prefetch),
        encoder_stage_layers=None,
        trust_remote_code=True,
        phase_parallel={"encoder": {"mode": "pp", "ranks": "all", "replicas": getattr(options, "encoder_replicas", 1)},
                        "denoiser": {"mode": "pp", "ranks": "all", "replicas": getattr(options, "dit_replicas", 1)}, "decoder": {"mode": "dp", "ranks": "all"}},
    )
    engine.on_event = lambda event: observer.emit("phase_summary", values=event)
    try:
        results = engine.generate(range(len(rows)), sampling_for(rows[0]))
        if engine.rank == 0:
            summaries = [item.output.output for item in results]
            if {s["id"] for s in summaries} != {r["id"] for r in rows}:
                raise RuntimeError("Missing or extra decoded outputs")
        return dict(
            phase_events=engine.phase_events,
            completed=len(results),
            architecture=f"encoder DP{engine.phase_parallel.encoder.replicas} × PP{engine.phase_parallel.encoder.pp_size} / DiT DP{engine.phase_parallel.denoiser.replicas} × PP{engine.phase_parallel.denoiser.pp_size} / decoder request DP",
        )
    finally:
        engine.close()
