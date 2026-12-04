"""Public collective submission and stage barriers for finite H3 graphs."""

import json
import time
from contextlib import ExitStack
from graphlib import TopologicalSorter
from pathlib import Path
from tempfile import mkdtemp

import torch
import torch.distributed as dist

from ...graph.broker import PoolBroker
from ...graph.plan import GraphPlan, output_path
from ...graph.storage import atomic_file, write_json
from .condition_encoder import condition_params, encode_conditions


def _request_specs(plan, root, lengths):
    specs, roots, origins, ends = {}, {}, {}, {}
    members = set(plan.parents) | set(plan.parents.values())
    order = TopologicalSorter(
        {k: [plan.parents[k]] if k in plan.parents else [] for k in plan.requests}
    )
    for key in order.static_order():
        row = plan.requests[key]
        cid = row["condition_id"]
        params = condition_params(plan.conditions[cid], plan.sampling)
        parent = plan.parents.get(key)
        overlap = plan.overlaps.get(key, 0)
        start = ends[parent] - overlap if parent else 0
        if parent and (
            overlap < 5
            or overlap % 17 != 5
            or overlap >= min(params["frames"], specs[parent]["frames"])
            or any(params[k] != specs[parent][k] for k in ("width", "height"))
        ):
            raise ValueError(f"Incompatible continuation windows for {key}")
        if key in members and params["task"] != "ref2va":
            raise ValueError("AV history requires Ref2VA")
        ends[key] = start + params["frames"]
        family = roots[key] = roots[parent] if parent else key
        origins[family] = max(origins.get(family, 0), lengths[cid])
        specs[key] = dict(
            params,
            seed=row["seed"],
            text_tokens=lengths[cid],
            destination=str(output_path(root, row.get("output_latent_key", f"latents/{key}"))),
            window={"start": start, "overlap": overlap} if key in members else None,
        )
    for key in members:
        specs[key]["window"]["origin"] = origins[roots[key]]
    return specs


def _run_phases(engine, plan, root, trace_nvtx):
    from .graph_worker import GraphWorker, decode_files, validate_final_latent
    from .phase_completion import complete_phase
    from .phase_dispatch import map_phase
    from .replica_dispatch import replica_dispatch

    directory = root / "_graph"
    handles, lengths = {}, {}

    def store_condition(cid, length, encoded):
        path = directory / f"condition-{len(handles)}.pt"
        with atomic_file(path) as stream:
            torch.save(encoded, stream)
        handles[cid], lengths[cid] = str(path), length

    engine._phase(
        "graph_encode",
        lambda: encode_conditions(
            engine,
            plan.conditions if engine.is_ingress else None,
            asset_root=plan.root if engine.is_ingress else None,
            sampling=plan.sampling if engine.is_ingress else None,
            work_dir=directory,
            on_condition=store_condition,
        ),
    )
    specs = engine._leader(lambda: _request_specs(plan, root, lengths))
    with ExitStack() as logs:
        stream = engine._leader(
            lambda: logs.enter_context((directory / "pool-0.jsonl").open("w", buffering=1))
        )
        trace = engine._finish_dit(
            lambda: logs.enter_context(
                (root / f"dit-rank-{engine.rank}.jsonl").open("w", buffering=1)
            )
        )

        def event(name, **fields):
            stream.write(json.dumps(dict(time=time.monotonic(), event=name, **fields)) + "\n")

        pool = engine._leader(lambda: plan.pool(handles, event))
        with replica_dispatch((pool, specs), engine.cpu_group, broker_factory=PoolBroker) as (
            client,
            _,
        ):
            worker = GraphWorker(client, trace, engine.rank, trace_nvtx=trace_nvtx)

            def denoise():
                try:
                    return engine._denoise(None, None, graph_worker=worker)
                except BaseException as exc:
                    client.abort(str(exc))
                    raise

            engine._phase("graph_dit", lambda: complete_phase(denoise, name="Graph DiT"))

    def decode_inputs():
        inputs = []
        for key, row in plan.requests.items():
            latent = pool.resources["latent/" + key]
            video = output_path(root, row.get("output_video_key", f"videos/{key}.mp4"))
            inputs.append((key, latent, str(video), specs[key]))
        return inputs

    inputs = engine._leader(decode_inputs)
    ranks = engine.phase_parallel.decoder.ranks

    def validate_shard(shard):
        for key, latent, _, spec in shard:
            try:
                validate_final_latent(latent, spec)
            except Exception as exc:
                raise ValueError(f"Invalid final latent for {key} at {latent}: {exc}") from exc
        return [None] * len(shard)

    engine._phase(
        "graph_validate_latents", lambda: map_phase(inputs, validate_shard, ranks, engine.cpu_group)
    )
    engine._phase(
        "graph_decode",
        lambda: map_phase(
            inputs, lambda shard: decode_files(engine, shard), ranks, engine.cpu_group
        ),
    )

    def finish():
        result = {k: {"final_latent": lat, "video": vid} for k, lat, vid, _ in inputs}
        write_json(root / "results.json", result)
        return root / "results.json"

    return engine._leader(finish)


def execute_graph(engine, xml, *, output_dir=None, trace_nvtx=False):
    """Run collectively on all PP ranks. output_dir must be a fresh directory."""
    from .runtime import H3Runtime

    if engine.closed or engine.running:
        raise RuntimeError("Phased engine must be open and idle")
    engine.running = True
    engine.phase_events, engine.timeline_events = [], []
    try:
        engine._make_worker()

        def initialize():
            plan = GraphPlan.load(xml)
            if plan.parents and Path(engine.model).name != "Ref2VA":
                raise ValueError("AV history requires a native Ref2VA partition")
            if plan.parents and (
                engine.config.memory_limits is not None or engine.config.update_location == "tail"
            ):
                raise ValueError("Ref2VA history uses ingress updates and count-based admission")
            if output_dir is None:
                root = Path(mkdtemp(prefix="graph-", dir=Path(xml).resolve().parent))
            else:
                root = Path(output_dir).resolve()
                root.mkdir(parents=True, exist_ok=False)
            (root / "_graph").mkdir()
            return plan, root

        job = engine._leader(initialize)
        plan, root = job if engine.is_ingress else (None, None)
        location = [root]
        dist.broadcast_object_list(location, src=0, group=engine.cpu_group)
        with H3Runtime.context(engine):
            return _run_phases(engine, plan, location[0], trace_nvtx)
    finally:
        engine._release_job()
