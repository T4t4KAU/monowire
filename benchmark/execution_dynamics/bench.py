"""Real H3 block PP with controlled synthetic request lengths, no encoder/decoder.
Feedback evolves the hidden through the actual blocks; it is not an Euler sampler.
"""

import asyncio
import contextlib
import gc
import json
import logging
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from memory_probe import MemoryProbe
from request_adapter import RequestAdapter
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_pp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTBlock,
)
from workload_policy import WorkloadPolicy

import monowire.models.h3.adapter as h3_module
from monowire.channels import close_channels, create_channels
from monowire.continuous import ContinuousConfig
from monowire.continuous_engine import ContinuousEngine
from monowire.models.h3.adapter import H3StageAdapter, compute_stage
from monowire.models.h3.packing import pack_requests
from monowire.partition import build_stage_blocks
from monowire.topology import PipelineTopology
from monowire.transport import PipelineExecutor, serve_stage

logging.getLogger("monowire.continuous_engine").setLevel(logging.WARNING)
root = Path(os.environ["PROFILE_OUTPUT"])
root.mkdir(exist_ok=True, parents=True)
case = json.loads(os.environ["CASE_CONFIG"])
rank = int(os.environ["RANK"])
device = int(os.environ["LOCAL_RANK"])
torch.set_num_threads(1)
torch.cuda.set_device(device)
torch.manual_seed(41 + rank)
init_distributed_environment(
    world_size=8, rank=rank, local_rank=device, distributed_init_method="env://", backend="nccl"
)
initialize_model_parallel(pipeline_parallel_size=8, backend="nccl")
vc = VllmConfig()
od = OmniDiffusionConfig(
    parallel_config=DiffusionParallelConfig(pipeline_parallel_size=8), num_gpus=8
)
topology = PipelineTopology((6, 7, 7, 6, 6, 6, 6, 6), buffer_size=2, receive_prefetch=2)
start_layer, end_layer = topology.layer_range(rank)
model = torch.nn.Module()
model.pp_group = get_pp_group()
model.start_layer = start_layer
model.end_layer = end_layer
model.adaln_cache = None
arch = MiniMaxH3DiTArchConfig()
with set_current_vllm_config(vc), torch.device(f"cuda:{device}"):
    model.blocks = build_stage_blocks(
        50, start_layer, end_layer, lambda i: MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{i}")
    )
model.eval()
wp = Path(os.environ["H3_WEIGHTS"])
wm = json.loads((wp / "model.safetensors.index.json").read_text())["weight_map"]
owned = {
    k: v
    for k, v in wm.items()
    if k.startswith("blocks.") and start_layer <= int(k.split(".")[1]) < end_layer
}
for shard in sorted(set(owned.values())):
    with safe_open(str(wp / shard), framework="pt", device="cpu") as f:
        for k, s in owned.items():
            if s == shard:
                target = dict(model.named_parameters())[k]
                target.data.copy_(f.get_tensor(k).to(target.device))
torch.cuda.synchronize()
assert len(owned) == len(list(model.named_parameters())), (
    len(owned),
    len(list(model.named_parameters())),
)
lengths = case.get("lengths", [1024, 4096, 16384])
# Identical inputs for a given request ID across all cases. Only tiny metadata is retained on CPU.
templates = {}
for length in lengths:
    gen = torch.Generator(device=f"cuda:{device}").manual_seed(42000 + length)
    templates[length] = dict(
        hidden=torch.randn(
            length, 5376, device=f"cuda:{device}", dtype=torch.bfloat16, generator=gen
        ),
        arguments=dict(
            t_emb=torch.randn(1, 2688, device=f"cuda:{device}", dtype=torch.bfloat16, generator=gen)
            * 0.1,
            combined_indices=torch.zeros(length, device=f"cuda:{device}", dtype=torch.int64),
            rope_table=torch.randn(length, 96, device=f"cuda:{device}", generator=gen) * 0.1,
            cu_seqlens=torch.tensor([0, length], device=f"cuda:{device}", dtype=torch.int32),
            max_seqlen=length,
            packed_total=length,
            num_requests=1,
            video_layout=None,
            vsa_prefix_segments=(),
            vdn_window=None,
        ),
        adaln_key=None,
    )


@contextlib.contextmanager
def ctx():
    with (
        torch.inference_mode(),
        set_current_vllm_config(vc),
        set_forward_context(vllm_config=vc, omni_diffusion_config=od),
    ):
        yield


# Isolated local stage calibration, equal shapes on every rank, no communication.
cal = []
with ctx():
    for length in lengths:
        bs = 1
        saved, _ = pack_requests([templates[length]] * bs)
        ms = []
        for it in range(8):
            p = dict(saved)
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            z = torch.cuda.Event(enable_timing=True)
            a.record()
            compute_stage(model, p)
            z.record()
            z.synchronize()
            if it >= 3:
                ms.append(a.elapsed_time(z))
            assert torch.isfinite(p["hidden"]).all().item()
            del p
        cal.append(dict(length=length, bs=bs, median_ms=statistics.median(ms), cuda_ms=ms))
        del saved
(root / f"calibration-rank{rank}.json").write_text(json.dumps(cal, indent=2))
if rank != 0:
    templates.clear()
gc.collect()
torch.cuda.empty_cache()
dist.barrier(group=model.pp_group.cpu_group)


policy = WorkloadPolicy(case.get("target_ms", 0))


class BenchmarkStage(H3StageAdapter):
    accepts_batch = staticmethod(policy.accepts)


cfg = ContinuousConfig(
    max_active_requests=case["active"],
    microbatch_size=case["bs"],
    downstream_batch_size=case["bs"],
    queue_policy="count",
    prefix_buffer_batches=2,
)


class Runtime:
    rank = rank
    ingress_replicas = 1

    def __init__(self):
        self.channels = create_channels(topology, f"cuda:{device}")

    def context(self):
        return ctx()

    def create_adapter(self):
        return RequestAdapter(templates, model, policy)

    def create_executor(self):
        return PipelineExecutor(BenchmarkStage(model), topology, self.channels)

    def serve(self):
        serve_stage(
            BenchmarkStage(model),
            topology,
            self.channels,
            batch_size=case["bs"],
            on_event=stage_event,
        )

    def close(self):
        close_channels(self.channels)


def requests_for(mode, n):
    if mode == "alternating":
        return [
            dict(id=f"{length}:{i}", length=length, index=i)
            for i in range(n // len(lengths))
            for length in lengths
        ]
    return [
        dict(id=f"{length}:{i}", length=length, index=i)
        for length in (lengths if case.get("group_ascending") else reversed(lengths))
        for i in range(n // len(lengths))
    ]


events = []
stage_events = []
states = []
max_active = 0
completed_steps = 0
engine = None
residency = None

memprobe = (
    MemoryProbe(root, model, templates, lambda: engine._scheduler if engine else None)
    if rank == 0 and case.get("memory_probe", False)
    else None
)

original_compute = h3_module.compute_stage


def checked_compute(*args, **kwargs):
    try:
        if residency:
            residency.sample("compute_before")
        result = original_compute(*args, **kwargs)
        if residency:
            residency.sample("compute_after")
        return result
    except torch.cuda.OutOfMemoryError:
        if memprobe:
            memprobe.sample("oom_compute", args[1] if len(args) > 1 else kwargs)
        raise


h3_module.compute_stage = checked_compute


def stage_event(e):
    stage_events.append(e)
    if residency:
        residency.sample("stage:" + e["event"])


def event(e):
    global max_active, completed_steps
    if e["event"] == "step_completed":
        completed_steps += 1
    if e["event"] in ["admitted", "dispatched", "step_completed", "released"] or case.get(
        "diagnostic"
    ):
        events.append(e)
    s = engine._scheduler
    if residency:
        residency.sample("scheduler:" + e["event"])
    if memprobe:
        memprobe.sample(e["event"])
    if s is not None:
        max_active = max(max_active, len(s.active))
        if case.get("diagnostic"):
            states.append(
                dict(
                    time=e["time"],
                    event=e["event"],
                    active=len(s.active),
                    pending=len(s.pending),
                    inflight=len(s.tasks),
                    ready=sum(map(len, s.ready.values())),
                    ingress=sum(map(len, s.ingress.values())),
                    can_submit=s.executor.can_submit,
                )
            )


async def run_group(items, steps):
    completed = 0
    gate = asyncio.Event()
    gate.set()
    boundary = []

    async def source():
        nonlocal completed
        if rank:
            return
        for i, item in enumerate(items):
            if case["mode"] == "strict" and i and item["length"] != items[i - 1]["length"]:
                while completed < i:
                    gate.clear()
                    if completed < i:
                        await gate.wait()
                boundary.append(
                    dict(time=time.monotonic(), completed=completed, next_length=item["length"])
                )
            yield item["id"], item, steps

    results = []
    async for result in engine.stream(source()):
        if result.error:
            raise RuntimeError(result.error)
        results.append(dict(id=result.request_id, **result.output))
        completed += 1
        gate.set()
    return results, boundary


# A separate short service warms model kernels and all NCCL edges; it is excluded.
rt = Runtime()
engine = ContinuousEngine(rt, cfg)
try:
    with ctx():
        warm, _ = asyncio.run(run_group(requests_for("alternating", 24), 1))
        torch.cuda.synchronize()
        if rank == 0:
            assert all(x["summary"][-1].item() == 1 for x in warm)
        del warm
finally:
    rt.close()
dist.barrier(group=model.pp_group.cpu_group)
gc.collect()
torch.cuda.empty_cache()
rt = Runtime()
engine = ContinuousEngine(rt, cfg)
engine.on_event = event
probe = None
if case.get("diagnostic"):
    from gap_probe_bytes import GapProbe

    probe = GapProbe(rank, root)
dist.barrier(group=model.pp_group.cpu_group)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
baseline = torch.cuda.memory_allocated()
begin = time.monotonic()
residency = None
if case.get("residency_probe"):
    from residency_probe import ResidencyProbe

    residency = ResidencyProbe(root, rank, model, templates)
try:
    with ctx():
        results, boundary = asyncio.run(
            run_group(requests_for(case["mode"], case["requests"]), case["steps"])
        )
    torch.cuda.synchronize()
    local_end = time.monotonic()
    dist.barrier(group=model.pp_group.cpu_group)
    end = time.monotonic()
    if probe:
        probe.save()
    summaries = []
    for x in results:
        summary = x.pop("summary").cpu().tolist()
        assert summary[-1] == 1, summary
        summaries.append(dict(**x, summary=summary))
    if rank == 0:
        assert (
            len(results) == case["requests"] and len({x["id"] for x in results}) == case["requests"]
        )
        assert completed_steps == case["requests"] * case["steps"], completed_steps
        if case["mode"] == "strict":
            assert [x["completed"] for x in boundary] == [
                i * (case["requests"] // len(lengths)) for i in range(1, len(lengths))
            ]
    data = dict(
        case=case,
        rank=rank,
        scope="real 50-block H3 PP with synthetic hidden and recurrent full-hidden feedback; no Euler sampler/encoder/decoder",
        start=begin,
        local_end=local_end,
        end=end,
        seconds=end - begin,
        local_seconds=local_end - begin,
        baseline_allocated=baseline,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        max_active=max_active,
        completed_steps=completed_steps,
        boundaries=boundary,
        summaries=summaries,
        events=events,
        stage_events=stage_events,
        states=states,
        backend=model.blocks[start_layer].attn.attention.attn_backend.get_name(),
        layers=[start_layer, end_layer],
    )
    (root / f"rank{rank}.json").write_text(json.dumps(data))
    print("PASS", rank, case["id"], round(end - begin, 3), flush=True)
finally:
    if residency:
        residency.close()
    rt.close()
    destroy_model_parallel()
    destroy_distributed_environment()
