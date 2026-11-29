"""Scoped benchmark hooks; restore every method on exit, including on failure."""

import functools
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def instrument(observer, *, monowire=False):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, MiniMaxH3VideoVAE

    with ExitStack() as stack:
        if monowire:
            import torch

            if torch.cuda.is_available():
                from monowire.models.h3 import update_triton

                original_update = update_triton.fused_update
                variants = set()

                def observed_update(latents, predictions, static, schedule):
                    key = tuple((name, tuple(latents[name].shape), str(latents[name].dtype),
                                 str(predictions[name].dtype), static[name].get("anchor") is not None,
                                 static[name].get("locked") is not None) for name in ("video", "audio"))
                    if key not in variants:
                        variants.add(key)
                        observer.emit("fused_variant_first_use", variant=key,
                                      warmup=getattr(observer, "warming_updates", False))
                    return original_update(latents, predictions, static, schedule)

                stack.enter_context(patch.object(update_triton, "fused_update", observed_update))
            if observer.diagnostic:
                from .storage_probe import storage_probe

                stack.enter_context(storage_probe(observer))

        def wrap(cls, method, category, gpu=True):
            original = getattr(cls, method)
            calls = 0

            @functools.wraps(original)
            def measured(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                metadata = {}
                states = None
                if method == "denoise_step":
                    states = kwargs.get("states")
                    if states is None:
                        states = args[0].states
                    metadata = dict(
                        ids=[s.request_id for s in states],
                        steps=[s.step_index for s in states],
                        batch=len(states),
                        latent_shapes=[list(s.latents.shape) for s in states],
                    )
                elif method == "prepare_batch":
                    metadata = dict(
                        ids=[s.request_id for s in args[0]],
                        steps=[s.step for s in args[0]],
                        batch=len(args[0]),
                    )
                elif method == "prepare_encode":
                    metadata = dict(request_id=args[0].request_id)
                elif method == "_encode_text_hidden":
                    metadata = dict(presentation_shape=list(args[0].shape))
                elif method == "_execute_batch":
                    metadata = dict(routes=args[0]["routes"], batch=len(args[0]["routes"]))
                if observer.diagnostic and method in {"_next_batch", "_execute_batch"}:
                    observer.emit(
                        "pipeline_queue_snapshot",
                        method=method,
                        pending=len(self.pending),
                        incoming=self.incoming.qsize(),
                        compute_inflight=len(self.computations.pending),
                        **metadata,
                    )
                with observer.span(
                    f"{cls.__name__}/{method}", category=category, gpu=gpu, **metadata
                ):
                    result = original(self, *args, **kwargs)
                if observer.diagnostic and calls % 32 == 1:
                    observer.memory(f"{cls.__name__}/{method}")
                    extra = {}
                    if method in {"denoise_step", "prepare_encode"}:
                        extra.update(weights=list(self.parameters()), buffers=list(self.buffers()))
                    elif method == "_execute_batch":
                        with self.incoming.mutex:
                            extra["receive_queue"] = list(self.incoming.queue)
                        extra.update(
                            pending=list(self.pending),
                            compute_inflight=list(self.computations.pending),
                        )
                        for destination, sender in self.senders.items():
                            with sender.queue.mutex:
                                extra[f"send_queue_{destination}"] = list(sender.queue.queue)
                        observer.emit(
                            "queue",
                            pending=len(self.pending),
                            ready=self.incoming.qsize(),
                            inflight=len(self.computations.pending),
                            accounted_resident_bytes=self.computations.used_bytes,
                            byte_accounting_enabled=self.computations.byte_capacity is not None,
                        )
                    observer.storage(
                        f"{cls.__name__}/{method}",
                        inputs=states if states is not None else args,
                        result=result,
                        **extra,
                    )
                return result

            stack.enter_context(patch.object(cls, method, measured))

        wrap(MiniMaxH3Pipeline, "prepare_encode", "prepare")
        wrap(MiniMaxH3Pipeline, "step_scheduler", "scheduler")
        # Native prepare_encode contains both encoding and latent initialization.
        wrap(MiniMaxH3Pipeline, "_encode_text_hidden", "encode")
        wrap(MiniMaxH3VideoVAE, "encode_image", "encode")
        wrap(MiniMaxH3VideoVAE, "decode_latent", "decode")
        wrap(MiniMaxH3AudioVAE, "decode_latent", "decode")
        if monowire:
            from monowire.models.h3.adapter import H3RequestAdapter, H3StageAdapter
            from monowire.models.h3.encoder_pp import QwenPPTextModel

            # Count one actual DiT stage call per rank. Counting preparation as
            # another DiT call would start/stop rank0's capture twice as early.
            wrap(H3RequestAdapter, "prepare_batch", "prepare")
            wrap(H3StageAdapter, "compute", "dit")
            wrap(QwenPPTextModel, "forward", "encode")
            if observer.diagnostic:
                # Narrow CPU ranges only during an active Nsight window. These
                # expose synchronous commit work without changing its execution.
                from vllm_omni.diffusion.models.minimax_h3 import (
                    scheduling_minimax_h3_euler_ancestral as solver,
                )
                from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
                    MiniMaxH3DiTModel,
                )

                def trace_call(owner, method, label):
                    original = getattr(owner, method)

                    @functools.wraps(original)
                    def traced(*args, **kwargs):
                        if not observer.nvtx or not observer.capture_active:
                            return original(*args, **kwargs)
                        with observer.span(label, category="commit_probe", gpu=False):
                            return original(*args, **kwargs)

                    stack.enter_context(patch.object(owner, method, traced))

                from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
                    MiniMaxH3DenoiseBranch,
                )

                from monowire.models.h3.input_preparation import InputPreparation

                trace_call(H3RequestAdapter, "_ready_time_inputs", "prepare/time_readiness")
                trace_call(InputPreparation, "ready", "prepare/time_inputs")
                trace_call(MiniMaxH3DenoiseBranch, "forward_kwargs", "prepare/forward_kwargs")
                trace_call(MiniMaxH3DiTModel, "prepare_transformer_forward", "prepare/transformer")
                trace_call(MiniMaxH3DiTModel, "_embed", "prepare/embed")
                trace_call(H3RequestAdapter, "_commit", "commit/request_update")
                trace_call(
                    MiniMaxH3DiTModel,
                    "finish_transformer_forward",
                    "commit/output_projection",
                )
                trace_call(solver, "_require_finite_tensor", "commit/finite_check")
                trace_call(solver, "_validate_unit_timestep", "commit/timestep_check")
                from monowire.models.h3 import tail
                from monowire.residency import RequestDataManager

                trace_call(tail, "update_latents", "tail/latent_update")
                trace_call(tail, "check_status", "tail/status_check")
                trace_call(RequestDataManager, "_copy", "state/transfer")
                trace_call(RequestDataManager, "register_initial_async", "admission/submit_upload")
                trace_call(RequestDataManager, "_upload_initial", "admission/upload")

                from monowire.channels import BufferedSender, InFlightQueue, TensorChannel
                from monowire.transport import _StageService

                for cls, method, category in (
                    (_StageService, "_next_batch", "input_wait"),
                    (_StageService, "_execute_batch", "pipeline"),
                    (InFlightQueue, "reserve", "capacity_wait"),
                    (BufferedSender, "submit", "send_submit"),
                    (TensorChannel, "send", "communication"),
                    (TensorChannel, "recv", "communication"),
                ):
                    wrap(cls, method, category, gpu=False)
        else:
            wrap(MiniMaxH3Pipeline, "denoise_step", "dit")
        yield
