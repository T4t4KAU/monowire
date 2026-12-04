"""Single-node H3 stages built from the native vLLM-Omni checkpoint modules."""

from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace

import torch
from monowire.models.h3.packing import pack_block_kwargs
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native


def begin_step(model, state):
    schedule = native._minimax_h3_step_schedule(state)
    branch = state.extra[native._STEP_BRANCH]
    video, vt = native.minimax_h3_prepare_edit_rows(
        state.latents, branch.update_mask_dev, state.extra.get(native._STEP_VIDEO_EDIT),
        schedule["t_video"], schedule["imgvid_cond_timestep"], sigma=schedule["sigma_video"],
    )
    audio, at = native.minimax_h3_prepare_edit_rows(
        state.extra[native._STEP_AUDIO_ROWS], branch.audio_update_mask_dev,
        state.extra.get(native._STEP_AUDIO_EDIT), schedule["t_audio"],
        schedule["audio_ref_cond_timestep"], sigma=schedule["sigma_audio"],
    )
    inputs = branch.forward_kwargs(
        video_rows=video, audio_rows=audio, t_video=schedule["t_video"], t_audio=schedule["t_audio"],
        imgvid_cond_timestep=schedule["imgvid_cond_timestep"],
        audio_ref_cond_timestep=schedule["audio_ref_cond_timestep"],
        video_target_timesteps=vt, audio_target_timesteps=at,
    )
    return model.prepare_transformer_forward(**inputs)


def move_fields(fields, device):
    # Dense native H3 uses tensors plus immutable scalar/layout metadata.
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in fields.items()}


class H3Stages:
    def __init__(self, pipeline, layers, *, trace=False):
        self.trace = trace
        self.pipeline = pipeline
        self.model = pipeline.transformer
        if sum(layers) != len(self.model.blocks):
            raise ValueError("Partition must cover every checkpoint block exactly once")
        self.devices = [torch.device("cuda", i) for i in range(len(layers))]
        self.blocks = []
        start = 0
        for count, device in zip(layers, self.devices, strict=True):
            blocks = self.model.blocks[start:start + count]
            blocks.to(device)
            self.blocks.append(blocks)
            start += count
        for name, module in self.model.named_children():
            if name != "blocks":
                module.to(self.devices[-1] if name == "final_layer" else self.devices[0])

    def prepare_tail(self, states):
        device = self.devices[-1]
        self.tail_states = []
        for state in states:
            branch = state.extra[native._STEP_BRANCH]
            tail = copy(state)
            tail.extra = {key: state.extra[key] for key in (
                native._STEP_VIDEO_SOLVER, native._STEP_AUDIO_SOLVER,
                native._STEP_SIGMAS_VIDEO, native._STEP_SIGMAS_AUDIO,
            )}
            for key in (native._STEP_COND_ANCHOR, native._STEP_AUDIO_ANCHOR,
                        native._STEP_VIDEO_EDIT, native._STEP_AUDIO_EDIT):
                value = state.extra.get(key)
                tail.extra[key] = None if value is None else value.to(device=device)
            tail.extra[native._STEP_BRANCH] = SimpleNamespace(**move_fields({
                key: getattr(branch, key)
                for key in ("update_mask_dev", "audio_update_mask_dev", "locked_audio_rows")
            }, device))
            tail.latents = state.latents.to(device, non_blocking=True)
            tail.extra[native._STEP_AUDIO_ROWS] = state.extra[native._STEP_AUDIO_ROWS].to(
                device, non_blocking=True
            )
            self.tail_states.append(tail)

    def forward(self, stage, states, packet):
        state = states[0]
        device = self.devices[stage]
        with torch.cuda.device(device), (torch.cuda.nvtx.range(
            f"sync_pp/stage{stage}/{state.request_id}/B{len(states)}/step{state.step_index}"
        ) if self.trace else nullcontext()):
            native.minimax_h3_publish_denoise_progress(
                state.step_index, state.extra[native._STEP_SIGMAS_VIDEO][state.step_index],
                len(state.timesteps),
            )
            if stage == 0:
                parts = [begin_step(self.model, item) for item in states]
                tensors, arguments, contexts = zip(*parts)
                lengths = [tensor.shape[0] for tensor in tensors]
                hidden = tensors[0] if len(tensors) == 1 else torch.cat(tensors)
                kwargs = arguments[0] if len(parts) == 1 else pack_block_kwargs(arguments)
            else:
                hidden, kwargs, contexts, lengths = packet
                hidden = hidden.to(device, non_blocking=True)
                kwargs = move_fields(kwargs, device)
            for block in self.blocks[stage]:
                hidden = block(hidden, **kwargs)
            if stage == len(self.blocks) - 1:
                return [
                    self.model.finish_transformer_forward(rows, **move_fields(ctx, device))
                    for rows, ctx in zip(hidden.split(lengths), contexts, strict=True)
                ]
            return hidden, kwargs, contexts, lengths

    def update(self, states, predictions):
        with torch.cuda.device(self.devices[-1]):
            for tail, (video, audio) in zip(self.tail_states, predictions, strict=True):
                tail.extra[native._STEP_AUDIO_NOISE_PRED] = audio
                self.pipeline.step_scheduler(tail, video)
            for state, tail in zip(states, self.tail_states, strict=True):
                state.latents = tail.latents.to(self.devices[0], non_blocking=True)
                state.extra[native._STEP_AUDIO_ROWS] = tail.extra[native._STEP_AUDIO_ROWS].to(
                    self.devices[0], non_blocking=True
                )
                state.step_index = tail.step_index

    def synchronize(self):
        with torch.cuda.nvtx.range("sync_pp/synchronize") if self.trace else nullcontext():
            for device in self.devices:
                torch.cuda.synchronize(device)
