"""Native H3 request state and stage operations for continuous serving."""

import asyncio
from contextlib import nullcontext
from dataclasses import fields, is_dataclass
from functools import partial
from uuid import uuid4

import torch

from ...async_utils import await_completion
from ...channels import _clear_exception_frames, ready_event, record_stream
from ...continuous import PreparedStep
from ...memory import storage_bytes
from ...residency import DataHandle
from ...tensor_payload import SharedTensor, TensorParts
from .input_preparation import InputPreparation
from .io import CodecWorker
from .packing import pack_requests, validate_block_kwargs

_UNSPECIFIED = object()

# Native branch attributes and all static kwargs that share each position tensor.
_PROJECTION_POSITIONS = {
    "infer_out_pos": ("img_pos_dev", ("img_pos_info", "img_pos_for_infer_output_info")),
    "audio_pos": ("audio_pos_dev", ("audio_pos_info",)),
}


def _host_inputs(value, depth=0):
    """Check device metadata only. Unknown objects keep producer-stream ordering."""
    if depth > 32:
        return False
    if isinstance(value, torch.Tensor):
        # A user-provided pinned buffer may still be receiving a D2H copy.
        return value.device.type == "cpu" and not value.is_pinned()
    if isinstance(value, torch.Generator):
        return value.device.type == "cpu"
    if isinstance(value, dict):
        return all(_host_inputs(item, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_host_inputs(item, depth + 1) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return all(_host_inputs(getattr(value, f.name), depth + 1) for f in fields(value))
    return value is None or isinstance(value, (str, bytes, int, float, bool))


class _StateAdmissionPending(BufferError):
    def __init__(self, context, size):
        super().__init__("Initial state is awaiting capacity before allocation")
        self.context, self.size = context, size


class H3RequestAdapter:
    """Own native request state only at ingress; reuse upstream Euler and VAE."""

    batch_trace = None
    memory_pool = None
    state_link = None

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.memory_pool = getattr(pipeline, "monowire_memory_pool", None)
        self.io = CodecWorker(pipeline.device)
        self.state_link = getattr(pipeline, "monowire_state_link", None)
        self.async_preparation = self.state_link is not None
        # CodecWorker drains issued work before propagating task cancellation.
        self.cancellable_admission = self.state_link is not None
        self.admission_lock = asyncio.Lock()
        self._memory_keys = {}

    def poll(self):
        if self.state_link is not None:
            self.state_link.manager.poll()

    def release_memory_lease(self, request_id, lease):
        # Keep this mapping through failed admission, which may never return a
        # state to the scheduler but can still own an unfinished migration.
        key = self._memory_keys.pop(request_id, None)
        if key is None:
            self.memory_pool.release_after_compute(lease)
        else:
            self.state_link.manager.retire_request(
                key, credit=lease, event=ready_event(self.pipeline.device))

    def abort_waiters(self, error):
        if self.state_link is not None:
            self.state_link.manager.abort_waiters(error)

    def estimate_request_bytes(self, value):
        """Conservative token-scaled reservation, including one returned hidden.

        This coefficient is configurable and validated against live request state.
        It is not a kernel-workspace estimate; that has a separate runtime reserve.
        """
        from vllm_omni.diffusion.models.minimax_h3.packed_sequence import (
            MINIMAX_H3_SEQ_ALIGN,
        )

        prompt, sampling = value
        extra = sampling.extra_args or {}
        c = self.pipeline._extract_encoder_conditioning(prompt)
        if c.task not in {"t2va", "fl2va"} or c.guide_blocks or c.video_edit_clean_rows is not None:
            raise ValueError("Byte admission currently supports plain T2V/first-frame I2V only")
        if c.audio_edit_clean_rows is not None or extra.get("latent_upscale"):
            raise ValueError("Byte admission does not yet cover editing/upscaling")
        if c.task == "fl2va" and len(c.visual_condition_shapes) != 1:
            raise ValueError("Byte admission currently requires a single image condition")
        if c.keyframe_frame_indices not in ((), (0,)):
            raise ValueError("Byte admission currently requires first-frame conditioning")
        if extra.get("pad_seq_len") is not None:
            raise ValueError("Byte admission does not yet cover explicit sequence padding")
        visual = sum(t * (h // 2) * (w // 2) for t, h, w in c.visual_condition_shapes)
        tokens = (
            c.hidden_states.shape[0]
            + visual
            + 2 * c.audio_t
            + c.latent_t * (c.height // 32) * (c.width // 32)
        )
        tokens = (tokens + MINIMAX_H3_SEQ_ALIGN - 1) // MINIMAX_H3_SEQ_ALIGN * MINIMAX_H3_SEQ_ALIGN
        limits = self.pipeline.monowire_memory_limits
        return int(tokens * limits.request_bytes_per_token + limits.request_fixed_bytes)

    async def estimate_request_bytes_async(self, value, *, ready=None):
        # The native layout decoder can read CPU memory or materialize a CUDA layout.
        return await self.io.run(self.estimate_request_bytes, value, ready=ready, host_reads=True)

    def _state_size(self, state):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        branch = state.extra[native._STEP_BRANCH]
        return branch, storage_bytes((state.latents, state.timesteps, state.extra, vars(branch)))

    def resident_payload(self, state):
        branch, _ = self._state_size(state)
        return state.latents, state.timesteps, state.extra, vars(branch)

    def estimate_stage_ms(self, state):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        branch = state.extra[native._STEP_BRANCH]
        # Independent attention documents for real rows and the padding suffix.
        # Linear projections and MLP process every packed row. Coefficients
        # approximate a 7-layer RTX 6000 Ada stage, fitted on the PP8 B1 trace.
        used = branch.used_len
        padding = branch.seq_len - used
        return 1.236e-6 * (used**2 + padding**2) + 0.05990 * branch.seq_len

    def estimate_step_bytes(self, state):
        branch, size = self._state_size(state)
        return int(size + 2 * branch.seq_len * 5376 * 2 + 1024**2)

    def validate_request_reservation(self, state, reserved):
        branch, size = self._state_size(state)
        # One result can await commit per active request, even while return I/O
        # delivers other tickets. Keep this allocation out of the feedback queue's
        # credit lifetime and inside the request's persistent reservation.
        required = size + branch.seq_len * 5376 * 2
        if required > reserved:
            raise ValueError(
                f"Request state/return needs {required} bytes; reserved only {reserved}"
            )

    def validate_inflight_reservation(self, state, prepared, reserved):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        branch = state.extra[native._STEP_BRANCH]
        size = storage_bytes(
            (state.latents, state.timesteps, state.extra, vars(branch), prepared.payload)
        )
        required = size + branch.seq_len * 5376 * 2
        if required > reserved:
            raise RuntimeError(f"In-flight context/return needs {required}; reserved {reserved}")

    def admission_dependencies(self, value):
        codec = getattr(self, "io", None)
        if codec is None or codec.device.type != "cuda":
            return {}
        # Called on the submitting stream before this request enters the queue.
        return {"ready": None if _host_inputs(value) else ready_event(self.pipeline.device)}

    def _prepare_encode(self, state, **kwargs):
        # Inspect external conditioning on the codec stream after the producer
        # event. Decoding its layout may read a device tensor back to the CPU.
        if kwargs.get("prepared_context") is None:
            self._validate_prompt(state.prompt, state.sampling)
        return self.pipeline.prepare_encode(state, **kwargs)

    def _validate_prompt(self, prompt, sampling):
        extra = sampling.extra_args or {}
        if self.pipeline.load_text_encoder or self.pipeline.load_vae_encoder:
            _, media = self.pipeline._extract_prompt(prompt)
            task = self.pipeline._resolve_task(
                extra.get("task"), media, audio_mode=extra.get("audio_mode", "native")
            )
            images = media.get("image") if media else None
            unsupported = (isinstance(images, (tuple, list)) and len(images) > 1
                           or extra.get("keyframe_frame_indices") not in (None, (), [], [0], (0,)))
        else:
            condition = self.pipeline._extract_encoder_conditioning(prompt)
            task = self.pipeline._resolve_task(condition.task)
            unsupported = (self.state_link is not None and
                           (condition.keyframe_frame_indices not in ((), (0,)) or bool(condition.guide_blocks)))
        if task not in {"t2va", "fl2va", "ref2va"}:
            raise ValueError("Continuous H3 supports t2va, fl2va and ref2va requests only")
        if self.state_link is not None and (task not in {"t2va", "fl2va"} or unsupported or extra.get("latent_upscale")):
            raise ValueError("Tail update supports plain T2VA/first-frame FL2VA only; use ingress")

    async def admit(self, key, value, *, ready=_UNSPECIFIED):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native
        from vllm_omni.diffusion.worker.utils import StepRequestState

        prompt, sampling = value
        if (sampling.extra_args or {}).get("sampler", "euler") != "euler":
            raise ValueError("Continuous H3 currently supports Euler only")
        if sampling.lora_request is not None:
            raise ValueError("Continuous H3 requires the original weights without request LoRA")
        state = StepRequestState(request_id=key, prompt=prompt, sampling=sampling)
        try:
            if ready is _UNSPECIFIED:
                ready = self.admission_dependencies(value).get("ready")
            if self.state_link is None:
                state = await self.io.run(self._prepare_encode, state, ready=ready, host_reads=True)
            else:
                state = await self._encode_managed(state, ready=ready)
            # Codec allocations now enter the DiT compute stream. Retain their
            # storage even if a request fails before its queued GPU work ends.
            record_stream(state.latents)
            record_stream(state.timesteps)
            record_stream(state.extra)
            record_stream(vars(state.extra[native._STEP_BRANCH]))
            if state.extra[native._STEP_TRANSFORMER] is not self.pipeline.transformer:
                raise ValueError("Continuous H3 requests must use the shared partition transformer")
            if self.state_link is not None:
                await self._register_managed(state)
            return state
        except BaseException as error:
            self.release(state)
            # A retained admission error owns the completed registration frames.
            # Clear their locals and drop inputs from this still-executing frame.
            _clear_exception_frames(error)
            del state, value, prompt, sampling, ready
            raise

    def prepare(self, state):
        """Queue only request state; allocate hidden rows when a batch has capacity.

        T2VA and FL2VA share one transformer. Ragged lengths, image conditions
        and timesteps remain request-local and can share its packed batch.
        """
        return PreparedStep(state.request_id, state.step_index, False, id(self.pipeline), state)

    def _prepare_step(self, state):
        if self.state_link is None:
            return self._prepare_native_step(state)
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        if not self.ready_to_prepare(self.prepare(state)):
            raise BufferError("Request data has not finished prefetching")
        leases = state.extra["monowire_data_leases"]
        self._bind_managed(state, leases[0].value, leases[1].value)
        try:
            prepared = self._prepare_native_step(state)
            step = state.step_index
            sigmas_v, sigmas_a = (state.extra[native._STEP_SIGMAS_VIDEO],
                                  state.extra[native._STEP_SIGMAS_AUDIO])
            schedule = native._minimax_h3_step_schedule(state)
            key = state.extra["monowire_data_key"]
            # Physical B1 preserves the block embedding in the hidden packet.
            # Only replace exact aliases; external projection contexts may differ.
            context = dict(prepared.payload.pop("output_context"))
            references = []
            shared = {"t_emb": prepared.payload["arguments"]["t_emb"],
                      "update_mask": leases[1].value["video"]["mask"],
                      "update_audio_mask": leases[1].value["audio"]["mask"]}
            for name, source in shared.items():
                if source is not None and context.get(name) is source:
                    del context[name]
                    references.append(name)
            for name, source in leases[1].value.get("positions", {}).items():
                candidate = context.get(name)
                if (isinstance(candidate, torch.Tensor) and candidate.dtype == source.dtype
                        and not candidate.is_neg() and candidate.is_set_to(source)):
                    del context[name]
                    references.append(name)
            message = dict(key=key, step=step, context=context, context_refs=tuple(references),
                           adaln_key=prepared.payload["adaln_key"],
                           final=step == len(sigmas_v) - 2,
                           schedule={"video": (schedule["t_video"], sigmas_v[step], sigmas_v[step + 1]),
                                     "audio": (schedule["t_audio"], sigmas_a[step], sigmas_a[step + 1])})
            if storage_bytes(message["context"]) > state.extra["monowire_context_bytes"]:
                raise ValueError("Output context exceeds its admission reservation")
            if step == 0:
                message.update(initial=leases[0].value, static=leases[1].value,
                               backing_bytes=state.extra["monowire_backing_bytes"])
            time_inputs = state.extra.pop("monowire_time_inputs", None)
            if time_inputs is not None:
                for lease in leases[2:]:
                    self.state_link.manager.release_on_current_stream(lease)
                time_inputs.retire()
                leases = state.extra["monowire_data_leases"] = leases[:2]
            prepared.payload.update(tail_state=message, state_route=(key, step),
                                    data_leases=leases, state=state, state_ready=ready_event(self.pipeline.device))
            return prepared
        finally:
            self._unbind_managed(state)

    async def _encode_managed(self, state, *, ready=None):
        """Only one admission holds codec context while awaiting state capacity.

        The wait leaves the codec worker available for decodes that free space;
        retries reuse the prepared context instead of repeating media encoding.
        """
        async with self.admission_lock:
            context = None
            while True:
                self.state_link.manager.check_active()
                try:
                    return await self.io.run(partial(
                        self._prepare_encode, prepared_context=context,
                        before_denoise=partial(self._reserve_initial_state, state)), state, ready=ready, host_reads=True)
                except _StateAdmissionPending as pending:
                    context = pending.context
                    ready = None  # Previous attempt drained this codec stream.
                while True:
                    try:
                        self._reserve_initial_state(state, context)
                        break
                    except _StateAdmissionPending:
                        # Ordinary backpressure has no shutdown deadline. Fatal
                        # failure aborts the manager; cancellation stops this task.
                        await asyncio.sleep(0.001)

    def _reserve_initial_state(self, state, context):
        """Nonblocking hook before native denoise-state construction."""
        if "monowire_initial_reservation" in state.extra:
            return

        def rows(name):
            value = context.get(name)
            return 0 if value is None else value.shape[0]

        video_cond, audio_cond = rows("visual_condition"), rows("audio_condition")
        video_rows = context["latent_t"] * (context["latent_h"] // 2) * (context["latent_w"] // 2) + video_cond
        audio_rows = context["audio_t"] * 2 + audio_cond
        latent_bytes = 4 * (96 * video_rows + 32 * audio_rows)
        # indices + anchor_indices partition the rows; row_map and bool mask
        # each cover all rows. Anchors/locked audio use FP32, as native H3 does.
        # Include one int64 output position per video/audio row.
        static_bytes = 25 * (video_rows + audio_rows) + 4 * (96 * video_cond + 32 * audio_cond)
        locked = context.get("locked_audio_rows")
        if locked is not None:
            static_bytes += locked.untyped_storage().nbytes() // locked.element_size() * 4
        # The supported non-editing path has at most five semantic time groups.
        # Reserve all inverse/row indices, masks and FP32 timestep embeddings,
        # including rows padded by the native packed-sequence builder (alignment 64).
        used_rows = context["text_embeddings"].shape[0] + video_rows + audio_rows
        seq_len = context.get("pad_seq_len") or ((used_rows + 63) // 64 * 64)
        context_bytes = (8 * seq_len + 9 * (video_rows + audio_rows)
                         + 5 * 4 * self.pipeline.transformer.arch.time_embed_dim)
        # Two auxiliary generations cover release events from the preceding step.
        input_bytes = 5 * (4 + 8 + 4 * self.pipeline.transformer.arch.time_embed_dim)
        backing_bytes = 2 * latent_bytes + static_bytes + 2 * context_bytes + 2 * input_bytes
        manager = self.state_link.manager
        if 2 * latent_bytes + static_bytes + context_bytes + input_bytes > manager.limits["device"]:
            raise ValueError("State GPU budget must fit update inputs, static state and output together")
        if max(latent_bytes, static_bytes, context_bytes, input_bytes) > manager.pinned_limit:
            raise ValueError("Host and pinned budgets must each fit one request dependency set")
        size = latent_bytes + static_bytes
        key = state.extra.setdefault("monowire_data_key", uuid4().hex)
        if self.memory_pool is not None:
            self._memory_keys[state.request_id] = key
        if not manager.reserve_request(key, backing_bytes):
            raise _StateAdmissionPending(context, size)
        state.extra["monowire_backing_bytes"] = backing_bytes
        state.extra["monowire_context_bytes"] = context_bytes
        # Eviction may need the entire pinned budget to make GPU capacity.
        # Never hold upload staging while waiting for that eviction.
        reservation = manager.reserve_output(size, request_id=key)
        if reservation is None:
            raise _StateAdmissionPending(context, size)
        staging_bytes = size if manager.device.type == "cpu" else 17 * (video_rows + audio_rows)
        try:
            staging = manager.reserve_staging(staging_bytes, request_id=key)
            if staging is None:
                raise _StateAdmissionPending(context, size)
        except BaseException:
            manager.discard_output(reservation)
            raise
        state.extra["monowire_initial_staging"] = staging
        state.extra["monowire_initial_reservation"] = reservation

    def _initial_static(self, state):
        """Build row indices on the codec worker while staging capacity is reserved."""
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        branch = state.extra[native._STEP_BRANCH]
        static = {}
        for name, mask, anchor, locked in (
            ("video", branch.update_mask, state.extra[native._STEP_COND_ANCHOR], None),
            ("audio", branch.audio_update_mask, state.extra[native._STEP_AUDIO_ANCHOR],
             branch.locked_audio_rows),
        ):
            if mask.device.type != "cpu":
                raise ValueError("Tail row indices must be derived from CPU layout metadata")
            indices = torch.nonzero(mask).flatten()
            anchors = torch.nonzero(~mask).flatten()
            mapping = torch.empty(mask.shape[0], dtype=torch.int64)
            mapping[indices] = torch.arange(indices.numel())
            mapping[anchors] = -torch.arange(1, anchors.numel() + 1)
            # Native encoding already uploaded these masks on the drained codec stream.
            device_mask = branch.update_mask_dev if name == "video" else branch.audio_update_mask_dev
            static[name] = dict(indices=indices, anchor_indices=anchors, row_map=mapping,
                                mask=device_mask, anchor=anchor, locked=locked)
        positions = {}
        for name, (attr, keys) in _PROJECTION_POSITIONS.items():
            source = getattr(branch, attr, None)
            if (isinstance(source, torch.Tensor) and source.dtype == torch.long and source.ndim == 1
                    and source.is_contiguous() and not source.is_neg()
                    and source.untyped_storage().nbytes() == source.numel() * source.element_size()
                    and all(isinstance(branch.static_kwargs.get(k), dict) and
                            branch.static_kwargs[k].get("position_ids") is source for k in keys)):
                positions[name] = source
        static["positions"] = positions
        state.extra["monowire_position_names"] = tuple(positions)
        return static

    async def _register_managed(self, state):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        if (state.extra.get(native._STEP_VIDEO_EDIT) is not None
                or state.extra.get(native._STEP_AUDIO_EDIT) is not None):
            raise ValueError("Tail update supports plain T2VA/first-frame FL2VA only; use ingress")
        key = state.extra["monowire_data_key"]
        # Encoding drained its producer stream before returning the masks.
        static = await self.io.run(self._initial_static, state, ready=None)
        manager = self.state_link.manager
        latent_bytes = storage_bytes({"video": state.latents, "audio": state.extra[native._STEP_AUDIO_ROWS]})
        static_bytes = storage_bytes(static)
        if 2 * latent_bytes + static_bytes > manager.limits["device"]:
            raise ValueError("State GPU budget must fit update inputs, static state and output together")
        if max(latent_bytes, static_bytes) > min(manager.limits["host"], manager.pinned_limit):
            raise ValueError("Host and pinned budgets must each fit one request dependency set")
        values = {DataHandle(key, "latents"): {
            "video": state.latents, "audio": state.extra[native._STEP_AUDIO_ROWS]},
            DataHandle(key, "static"): static}
        reservation = state.extra["monowire_initial_reservation"]
        staging = state.extra["monowire_initial_staging"]
        # CodecWorker has already completed the source tensors. Capturing the
        # scheduler's current stream here would add an unrelated DiT dependency.
        future = manager.register_initial_async(values, reservation=reservation, staging=staging)
        await await_completion(asyncio.wrap_future(future))
        state.extra.pop("monowire_initial_staging")
        state.extra.pop("monowire_initial_reservation")
        state.extra["monowire_locked_audio"] = static["audio"]["locked"] is not None
        self._unbind_managed(state)

    def _bind_managed(self, state, latents, static):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native
        branch = state.extra[native._STEP_BRANCH]
        state.latents, state.extra[native._STEP_AUDIO_ROWS] = latents["video"], latents["audio"]
        self._set_positions(state, branch, static.get("positions", {}))
        branch.update_mask_dev = static["video"]["mask"]
        branch.audio_update_mask_dev = static["audio"]["mask"]
        branch.static_kwargs["update_mask"] = branch.update_mask_dev
        branch.locked_audio_rows = static["audio"]["locked"]
        state.extra[native._STEP_COND_ANCHOR] = static["video"]["anchor"]
        state.extra[native._STEP_AUDIO_ANCHOR] = static["audio"]["anchor"]

    @staticmethod
    def _set_positions(state, branch, positions):
        for name in state.extra.get("monowire_position_names", ()):
            attr, keys = _PROJECTION_POSITIONS[name]
            value = positions.get(name)
            setattr(branch, attr, value)
            for key in keys:
                branch.static_kwargs[key]["position_ids"] = value

    def _unbind_managed(self, state):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native
        branch = state.extra[native._STEP_BRANCH]
        state.latents = state.extra[native._STEP_AUDIO_ROWS] = None
        state.extra[native._STEP_COND_ANCHOR] = state.extra[native._STEP_AUDIO_ANCHOR] = None
        self._set_positions(state, branch, {})
        branch.update_mask_dev = branch.audio_update_mask_dev = branch.locked_audio_rows = None
        branch.static_kwargs["update_mask"] = None

    def ready_to_prepare(self, prepared):
        if self.state_link is None or not hasattr(prepared.payload, "extra"):
            return True
        state = prepared.payload
        if state.extra.get("monowire_data_leases"):
            return True
        manager, key = self.state_link.manager, state.extra["monowire_data_key"]
        handles = {DataHandle(key, "latents"): state.step_index, DataHandle(key, "static"): 0}
        inputs = self._ready_time_inputs(state)
        if inputs is False:
            return False
        if inputs is not None:
            handles.update(inputs.requirements)
        acquired = manager.acquire_many(handles, output_bytes=manager.size(next(iter(handles))))
        if acquired is None:
            return False
        leases, reservation = acquired
        state.extra["monowire_data_leases"] = leases
        state.extra["monowire_output_reservation"] = reservation
        return True

    def _ready_time_inputs(self, state):
        """Advance input preparation without blocking the scheduling thread."""
        from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        branch = state.extra[native._STEP_BRANCH]
        transformer = state.extra[native._STEP_TRANSFORMER]
        if not hasattr(branch, "scalar_time_plan") or not hasattr(transformer, "time_embedder"):
            return None  # Lightweight/custom adapters without native timestep embedding.
        inputs = state.extra.get("monowire_time_inputs")
        if inputs is None:
            schedule = native._minimax_h3_step_schedule(state)
            plan = branch.scalar_time_plan(
                **{name: schedule[name] for name in (
                    "t_video", "t_audio", "imgvid_cond_timestep", "audio_ref_cond_timestep")},
                locked_audio=state.extra["monowire_locked_audio"],
            )
            inputs = InputPreparation(
                self.state_link.manager, state.extra["monowire_data_key"], state.step_index,
                plan, 5 * 4 * transformer.arch.time_embed_dim,
            )
            state.extra["monowire_time_inputs"] = inputs
        cache = transformer.adaln_cache
        digest = tensor_digest if cache is not None and cache.max_bytes else None
        with self.memory_pool.workspace() if self.memory_pool else nullcontext():
            if not inputs.ready(transformer.time_embedder, digest):
                return False
        return inputs

    def _prepare_native_step(self, state):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        transformer = state.extra[native._STEP_TRANSFORMER]
        branch = state.extra[native._STEP_BRANCH]
        schedule = native._minimax_h3_step_schedule(state)
        video_rows, video_times = native.minimax_h3_prepare_edit_rows(
            state.latents,
            branch.update_mask_dev,
            state.extra.get(native._STEP_VIDEO_EDIT),
            schedule["t_video"],
            schedule["imgvid_cond_timestep"],
            sigma=schedule["sigma_video"],
        )
        audio_rows, audio_times = native.minimax_h3_prepare_edit_rows(
            state.extra[native._STEP_AUDIO_ROWS],
            branch.audio_update_mask_dev,
            state.extra.get(native._STEP_AUDIO_EDIT),
            schedule["t_audio"],
            schedule["audio_ref_cond_timestep"],
            sigma=schedule["sigma_audio"],
        )
        time_inputs = state.extra.get("monowire_time_inputs")
        time_options = {}
        if time_inputs is not None:
            time_options["time_plan"] = state.extra["monowire_data_leases"][2].value
        inputs = branch.forward_kwargs(
            **time_options,
            video_rows=video_rows,
            audio_rows=audio_rows,
            t_video=schedule["t_video"],
            t_audio=schedule["t_audio"],
            imgvid_cond_timestep=schedule["imgvid_cond_timestep"],
            audio_ref_cond_timestep=schedule["audio_ref_cond_timestep"],
            video_target_timesteps=video_times,
            audio_target_timesteps=audio_times,
        )
        if time_inputs is not None:
            inputs["prepared_time_embedding"] = (
                state.extra["monowire_data_leases"][3].value, time_inputs.content_key)
        block_inputs = transformer.prepare_transformer_forward(**inputs)
        prepared = prepare_transformer_step(
            transformer,
            block_inputs,
            state.request_id,
            state.step_index,
            len(state.extra[native._STEP_SIGMAS_VIDEO]) - 1,
        )
        rope = prepared.payload["arguments"]["rope_table"]
        previous = state.extra.get("monowire_rope")
        if previous is None or previous[0] is not rope:
            previous = (rope, SharedTensor.snapshot(rope))
            state.extra["monowire_rope"] = previous
        prepared.payload["shared_rope"] = previous[1]
        return prepared

    def commit(self, state, prepared, output):
        with self.memory_pool.workspace() if self.memory_pool else nullcontext():
            return self._commit(state, prepared, output)

    def _commit(self, state, prepared, output):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        if self.state_link is not None:
            key = state.extra["monowire_data_key"]
            if (output.get("kind") != "tail_update" or output["key"] != key
                    or output["step"] != state.step_index or output["version"] != state.step_index + 1):
                raise ValueError("Stale or mismatched tail completion")
            manager = self.state_link.manager
            latents = {"video": output["video"], "audio": output["audio"]}
            ready = (output["local_ready"] if "local_ready" in output
                     else ready_event(self.pipeline.device))
            reservation = state.extra["monowire_output_reservation"]
            try:
                manager.publish(DataHandle(key, "latents"), latents, previous_version=state.step_index,
                                version=state.step_index + 1, ready=ready, reservation=reservation)
            except BaseException:
                manager.discard_output(reservation, value=latents, ready=ready)
                raise
            del state.extra["monowire_output_reservation"]
            state.step_index += 1
            for name in (native._STEP_VIDEO_SOLVER, native._STEP_AUDIO_SOLVER):
                state.extra[name].step_index = state.step_index
            return

        payload = prepared.payload
        transformer = payload["transformer"]
        cache_entry = payload["entry"]
        residual = None
        if cache_entry is not None and not prepared.hit:
            residual = output - payload["hidden"]
        if transformer.adaln_cache is not None:
            transformer.adaln_cache.prepare_from_key(
                payload["arguments"]["t_emb"], payload["adaln_key"]
            )
        video_velocity, audio_velocity = transformer.finish_transformer_forward(
            output, **payload["output_context"]
        )
        state.extra[native._STEP_AUDIO_NOISE_PRED] = audio_velocity
        self.pipeline.step_scheduler(state, video_velocity)
        if cache_entry is not None:
            transformer.request_cache.commit(
                cache_entry,
                prepared.step,
                prepared.hit,
                residual,
            )

    def prepare_batch(self, prepared):
        trace = self.batch_trace
        with (
            trace.ingress("prefix_compute", prepared) if trace else nullcontext(),
            self.memory_pool.workspace() if self.memory_pool else nullcontext(),
        ):
            return prepare_transformer_batch(
                [self._prepare_step(item.payload) for item in prepared]
            )

    def is_final_step(self, state, prepared):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        return prepared.step == len(state.extra[native._STEP_SIGMAS_VIDEO]) - 2

    def finished(self, state):
        return state.denoise_completed

    def _post_decode(self, state):
        """Keep the phased decoder's CPU handoff on the owning codec stream."""
        output = self.pipeline.post_decode(state)
        if getattr(output, "to_cpu", False):
            from .phase_utils import cpu_tree

            output.output = cpu_tree(output.output)
        return output

    async def finish(self, state):
        leases = []
        if self.state_link is not None:
            import asyncio
            key = state.extra["monowire_data_key"]
            manager = self.state_link.manager
            handles = {DataHandle(key, "latents"): state.step_index, DataHandle(key, "static"): 0}
            while (acquired := manager.acquire_many(handles)) is None:
                await asyncio.sleep(0.001)
            leases, empty_reservation = acquired
            manager.discard_output(empty_reservation)
            self._bind_managed(state, leases[0].value, leases[1].value)
        try:
            # acquire_many only returns completed replicas. Managed inputs do
            # not depend on unrelated DiT work queued on the dispatch stream.
            dependencies = {"ready": None} if self.state_link is not None else {}
            output = await self.io.run(self._post_decode, state, **dependencies)
        finally:
            if self.state_link is not None:
                self._unbind_managed(state)
                for lease in leases:
                    # CodecWorker drains decode and D2H even on cancellation.
                    self.state_link.manager.release(lease)
        record_stream(output)
        return output

    async def close(self):
        await self.io.close()

    def release(self, state):
        from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native

        if self.state_link is not None:
            staging = state.extra.pop("monowire_initial_staging", None)
            if staging is not None:
                self.state_link.manager.release_staging(staging)
            initial = state.extra.pop("monowire_initial_reservation", None)
            if initial is not None:
                self.state_link.manager.discard_output(initial, ready=ready_event(self.pipeline.device))
        if self.state_link is not None and "monowire_data_key" in state.extra:
            manager = self.state_link.manager
            for lease in state.extra.pop("monowire_data_leases", []):
                if not lease.closed:
                    manager.release_on_current_stream(lease)
            reservation = state.extra.pop("monowire_output_reservation", None)
            if reservation is not None:
                manager.discard_output(reservation)
            self.state_link.retire(state.extra["monowire_data_key"])
        transformer = state.extra.get(native._STEP_TRANSFORMER)
        if transformer is not None:
            transformer.request_cache.entries.pop(state.request_id, None)
        state.extra.clear()
        state.latents = None


def prepare_transformer_step(transformer, block_inputs, request_id, step, total_steps):
    """Prepare request-local embeddings and metadata without executing any blocks."""
    if transformer.start_layer != 0:
        raise ValueError("Request preparation requires the first pipeline stage")
    hidden, arguments, output_context = block_inputs
    arguments = dict(arguments)
    validate_block_kwargs(arguments)
    cache = transformer.request_cache
    policy = cache.config.policy
    probe_end = {
        "none": 0,
        "first_block": 1,
        "first_stage": transformer.end_layer,
        "first_stage_periodic": transformer.end_layer,
    }[policy]
    if cache.config.probe_blocks and cache.config.probe_blocks[-1] > probe_end:
        raise ValueError("All probe blocks must belong to the ingress stage")
    # The cached residual starts at this prefix output, including any skipped
    # local blocks for FirstBlockCache, or only downstream blocks for FirstStageCache.
    payload = {
        "hidden": hidden,
        "arguments": arguments,
        "entry": None,
        "next_layer": 0,
        "probe_end": probe_end,
        "total_steps": total_steps,
        "transformer": transformer,
        "output_context": output_context,
        "adaln_key": (
            transformer.adaln_cache.prepared_key(arguments["t_emb"])
            if transformer.adaln_cache is not None
            else None
        ),
    }
    # Different steps can pack: metadata preserves per-request timestep indices,
    # attention documents and positional embeddings. Prefix boundaries must match.
    return PreparedStep(
        request_id,
        step,
        False,
        (id(transformer), hidden.dtype, tuple(hidden.shape[1:]), probe_end),
        payload,
    )


def prepare_transformer_batch(prepared):
    """Execute a packed prefix once, then make independent request cache decisions."""
    if not prepared:
        return []
    first = prepared[0]
    if any(item.compatibility != first.compatibility for item in prepared):
        raise ValueError("Ingress batch contains incompatible requests")
    transformer = first.payload["transformer"]
    probe_end = first.payload["probe_end"]
    if not probe_end:
        return prepared
    cache = transformer.request_cache
    packet, lengths = pack_requests([item.payload for item in prepared])
    block_probes = dict.fromkeys(cache.config.probe_blocks)
    options = {"probe_residuals": block_probes} if block_probes else {}
    output = compute_stage(transformer, packet, end_layer=probe_end, **options)["hidden"]
    probe_chunks = [residual.split(lengths) for residual in block_probes.values()]
    outputs = output.split(lengths)
    probes = []
    for index, (item, hidden) in enumerate(zip(prepared, outputs, strict=True)):
        if probe_chunks:
            # Preserve each selected block's residual for independent comparison.
            probe = torch.stack([chunks[index] for chunks in probe_chunks])
        else:
            probe = hidden - item.payload["hidden"]
        probes.append(probe)
    entries = [cache.entry(item.request_id, item.step) for item in prepared]
    decisions = cache.should_reuse_batch(
        entries,
        probes,
        [item.step for item in prepared],
        [item.payload["total_steps"] for item in prepared],
    )
    for item, hidden, entry, hit in zip(prepared, outputs, entries, decisions, strict=True):
        item.hit = hit
        item.payload.update(hidden=hidden, entry=entry, next_layer=probe_end)
    return prepared


def compute_stage(transformer, packet, *, start_layer=None, end_layer=None, probe_residuals=None):
    """One actor exclusively owns its GPU and shared AdaLN cache."""
    start = transformer.start_layer if start_layer is None else start_layer
    end = transformer.end_layer if end_layer is None else end_layer
    if not transformer.start_layer <= start <= end <= transformer.end_layer:
        raise ValueError("Block range is outside the local pipeline stage")
    if start == end:
        return packet
    arguments = {key: value for key, value in packet.items() if key not in {"hidden", "adaln_key"}}
    rope = arguments.get("rope_table")
    if isinstance(rope, TensorParts):
        arguments["rope_table"] = rope.materialize()
    elif isinstance(rope, SharedTensor):
        arguments["rope_table"] = rope.value
    if transformer.adaln_cache is not None:
        transformer.adaln_cache.prepare_from_key(arguments["t_emb"], packet["adaln_key"])
    hidden = packet["hidden"]
    with torch.profiler.record_function(
        f"monowire/continuous/pp{transformer.pp_group.rank_in_group}/blocks"
    ):
        for index in range(start, end):
            block_input = hidden
            hidden = transformer.blocks[index](hidden, **arguments)
            if probe_residuals is not None and index + 1 in probe_residuals:
                probe_residuals[index + 1] = hidden - block_input
    packet["hidden"] = hidden
    return packet


class H3StageAdapter:
    """Model operations injected into the generic tensor pipeline executor."""

    def __init__(self, transformer):
        self.transformer = transformer
        self.group = transformer.pp_group

    def validate(self, prepared):
        if any(item.payload["transformer"] is not self.transformer for item in prepared):
            raise ValueError("A physical batch cannot mix H3 transformers")
        if prepared and any(
            item.payload["next_layer"] != prepared[0].payload["next_layer"] for item in prepared
        ):
            raise ValueError("A physical batch cannot mix cache prefix boundaries")

    def reuse(self, prepared):
        return [item.payload["hidden"] + item.payload["entry"].residual for item in prepared]

    def pack(self, prepared):
        packet, lengths = pack_requests([item.payload for item in prepared])
        self.compute(packet, start_layer=prepared[0].payload["next_layer"])
        return packet, lengths

    def compute(self, packet, *, start_layer=None):
        return compute_stage(self.transformer, packet, start_layer=start_layer)

    def export_requests(self, prepared):
        """Run the local miss suffix once, then expose independently routable rows."""
        if prepared[0].payload["next_layer"] == self.transformer.end_layer:
            outputs = [item.payload["hidden"] for item in prepared]
        else:
            packet, lengths = self.pack(prepared)
            outputs = packet["hidden"].split(lengths)
        exported = [
            {
                "hidden": hidden,
                "arguments": {
                    **item.payload["arguments"],
                    "rope_table": item.payload.get(
                        "shared_rope", item.payload["arguments"]["rope_table"]
                    ),
                },
                "adaln_key": item.payload["adaln_key"],
                "compatibility": (hidden.dtype, tuple(hidden.shape[1:])),
            }
            for item, hidden in zip(prepared, outputs, strict=True)
        ]
        for index, item in enumerate(prepared):
            if "state_route" in item.payload:
                exported[index]["state_route"] = item.payload["state_route"]
            if item.payload["entry"] is None:
                # Transport owns the packet. Only cached misses need an anchor.
                del item.payload["hidden"]
            if "state_route" in item.payload:
                item.payload = {"state_route": item.payload["state_route"]}
        return exported

    def combine_requests(self, items):
        packet, _ = pack_requests(items)
        return packet
