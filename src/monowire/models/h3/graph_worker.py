"""H3 workers consume handles and sampling parameters, without a graph."""

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, count
from pathlib import Path
from zipfile import ZipFile

import torch

from ...graph.storage import atomic_file
from .condition_encoder import sampling_params
from .phase_utils import cpu_tree


def bind_window(context, spec):
    from vllm_omni.diffusion.models.minimax_h3.continuation import (
        ContinuationWindow,
        bind_tail_guide,
    )

    if context["task"] != "ref2va":
        raise ValueError("H3 historical AV conditioning requires Ref2VA")
    window = ContinuationWindow(
        spec["start"], spec["start"] + context["num_frames"], spec["overlap"]
    )
    context.update(
        audio_t=window.audio_end - window.audio_start,
        temporal_offset=window.start * (40.0 / 24.0),
        media_time_origin=spec["origin"],
    )
    if window.overlap:
        context.pop("precomputed_initial_noise", None)
        context.pop("precomputed_visual_condition_noise", None)
        # The worker dereferences the producer's artifact; only the tail enters GPU memory.
        record = torch.load(spec["history_av"], map_location="cpu", weights_only=True, mmap=True)
        latents = record["payload"]["trajectory"]["latents"]
        bind_tail_guide(context, window, latents["video"][0], latents["audio"][0])


@dataclass(frozen=True)
class Published:
    request_id: str
    handle: str


class BatchTrace:
    """Match a host launch range to its GPU kernels via Nsight CUDA correlation IDs."""

    def __init__(self, emit, rank, pp_ranks):
        self.emit = emit
        self.rank = rank
        self.pp_ranks = pp_ranks
        self.sequence = count()

    @contextmanager
    def span(self, phase, **fields):
        label = f"monowire/graph/{phase}/r{self.rank}/{next(self.sequence)}"
        start = time.monotonic()
        try:
            with torch.cuda.nvtx.range(label):
                yield
        finally:
            self.emit(
                dict(
                    event=phase,
                    nvtx=label,
                    rank=self.rank,
                    host_start=start,
                    host_end=time.monotonic(),
                    **fields,
                )
            )

    def ingress(self, phase, prepared, tickets=()):
        fields = dict(requests=[(p.request_id, p.step) for p in prepared])
        if tickets:
            fields["tickets"] = list(tickets)
        return self.span(phase, **fields)

    def suffix(self, routes):
        # Transport routes carry pipeline-local owners. Tickets restart on each owner.
        routes = [(self.pp_ranks[owner], ticket, rows) for owner, ticket, rows in routes]
        return self.span("suffix_compute", routes=routes)

    def transfer(self, phase, channel, message):
        if "ticket" in message:
            # The separate ingress-to-tail state packet carries one top-level ticket.
            tickets = [(channel.source, message["ticket"])]
        elif "routes" in message:
            tickets = [(self.pp_ranks[owner], ticket) for owner, ticket, _ in message["routes"]]
        else:
            owner = channel.destination if channel.feedback else channel.source
            tickets = [(owner, item["ticket"]) for item in message.get("items", ())]
        return self.span(
            phase,
            source=channel.source,
            destination=channel.destination,
            channel="state" if "ticket" in message else "pipeline",
            owner_tickets=tickets,
        )


class GraphWorker:
    def __init__(self, client, trace, rank, *, trace_nvtx=False):
        self.trace_nvtx = trace_nvtx
        self.client = client
        self.trace = trace
        self.rank = rank

    async def run(self, engine, runtime):
        limit = engine.config.max_active_requests
        slots = asyncio.Semaphore(limit) if limit is not None else None
        destinations = {}
        trace_lock = threading.Lock()

        def emit(row):
            with trace_lock:
                self.trace.write(json.dumps({"time": time.monotonic(), **row}, default=str) + "\n")

        def scheduler_event(row):
            if row["event"] == "prefix_dispatched":
                for key, step in row["requests"]:
                    if step == 0:
                        emit({"event": "first_prefix_dispatch", "task_id": key})

        if self.trace_nvtx:
            batch_trace = BatchTrace(emit, self.rank, runtime.stage.group.ranks)
            runtime.stage.batch_trace = batch_trace
            state_channels = runtime.state_channels or {}
            for channel in chain(runtime.channels.values(), state_channels.values()):
                channel.transfer_span = batch_trace.transfer
        engine.on_event = scheduler_event
        runtime.on_stage_event = emit

        async def inputs():
            while True:
                if slots is not None:
                    await slots.acquire()
                while True:
                    item = await asyncio.to_thread(self.client, None)
                    if item is None:
                        return
                    key, spec = item
                    if spec is not None:
                        break
                prompt = await asyncio.to_thread(
                    torch.load, spec["condition"], map_location="cpu", weights_only=False
                )
                if spec["window"] is not None:
                    prompt["monowire_window"] = spec["window"]
                if self.trace_nvtx:
                    emit(
                        dict(
                            event="request_inputs",
                            task_id=key,
                            frames=spec["frames"],
                            text_tokens=spec["text_tokens"],
                            steps=spec["steps"],
                        )
                    )
                destinations[key] = spec["destination"]
                yield key, prompt, sampling_params(spec)

        async for item in engine.stream(inputs()):
            if item.error:
                raise RuntimeError(f"{item.request_id}: {item.error}")
            destination = destinations.pop(item.request_id)

            def persist():
                value = item.output.output
                record = cpu_tree(
                    {
                        "payload": {
                            "trajectory": {"latents": value["payload"]["trajectory"]["latents"]}
                        },
                        "metadata": {"minimax_h3_decode": value["metadata"]["minimax_h3_decode"]},
                    }
                )
                with atomic_file(destination) as stream:
                    torch.save(record, stream)

            start = time.monotonic()
            await asyncio.to_thread(persist)
            emit(
                {
                    "event": "latent_written",
                    "task_id": item.request_id,
                    "seconds": time.monotonic() - start,
                    "bytes": Path(destination).stat().st_size,
                }
            )
            await asyncio.to_thread(self.client, Published(item.request_id, destination))
            if slots is not None:
                slots.release()


def validate_final_latent(path, spec):
    # mmap validates the pickle and storage layout without retaining the job's tensors.
    # Streaming the archive CRCs also detects damage inside otherwise readable storage.
    with ZipFile(path) as archive:
        damaged = archive.testzip()
        if damaged is not None:
            raise ValueError(f"Checksum mismatch for {damaged}")
    record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    latents = record["payload"]["trajectory"]["latents"]
    for name, ndim in (("video", 5), ("audio", 3)):
        tensors = latents[name]
        if not isinstance(tensors, (list, tuple)) or len(tensors) != 1:
            raise ValueError(f"Expected one {name} latent")
        tensor = tensors[0]
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != ndim or not tensor.numel():
            raise ValueError(f"Expected a nonempty {ndim}-D {name} tensor")
    meta = record["metadata"]["minimax_h3_decode"]
    if (meta["height"], meta["width"]) != (spec["height"], spec["width"]):
        raise ValueError("Decode canvas differs from the request")
    if meta["preencode_mp4"] is not True:
        raise ValueError("Graph decoder requires MP4 output")
    if type(meta["preencode_batch_frames"]) is not int or meta["preencode_batch_frames"] < 1:
        raise ValueError("Invalid decode batch size")
    options = meta["video_codec_options"]
    if options is not None and not isinstance(options, dict):
        raise ValueError("Invalid video codec options")


def decode_files(engine, specs):
    from types import SimpleNamespace

    from ...continuous_engine import ContinuousOutput

    decoder = engine._load_decoder()
    results = []
    for key, latent, path, params in specs:
        record = torch.load(latent, map_location="cpu", weights_only=True, mmap=True)
        item = ContinuousOutput(key, SimpleNamespace(output=record))
        engine._decode([item], sampling_params(params), decoder=decoder)
        video, _ = item.output.output
        if not isinstance(video, bytes):
            raise ValueError("Expected H3 decoder to return encoded MP4")
        with atomic_file(path) as stream:
            stream.write(video)
        results.append(path)
    return results
