"""Summarize each backend independently, then compare eligible matching workloads.

python -m benchmark.video_production.analyze /path/to/campaign
Host intervals are inclusive and cannot be added to reconstruct wall time.
No SM saturation, bandwidth saturation or causal bubble claim is inferred here.
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def summarize_case(path):
    case = json.loads((path / "case.json").read_text())
    ranks = [json.loads(p.read_text()) for p in sorted(path.glob("rank*.json"))]
    if len(ranks) != case["world_size"] or any(r["status"] != "complete" for r in ranks):
        return dict(case=path.name, backend=case["backend"], status="incomplete", ranks=ranks)
    ranges, cuda, batches, memory = defaultdict(Counter), defaultdict(Counter), Counter(), {}
    progress, stored, queues = [], [], []
    completions = {}
    for event_path in sorted(path.glob("events-rank*.jsonl")):
        queue_peaks = Counter()
        storage_peaks = Counter()
        with event_path.open() as stream:
            for line in stream:
                event = json.loads(line)
                rank = event["rank"]
                kind = event["event"]
                if kind == "host_range":
                    ranges[rank][event["name"]] += (event["end_ns"] - event["start_ns"]) / 1e9
                elif kind == "cuda_stream_interval":
                    cuda[rank][event["name"]] += event["milliseconds"] / 1000
                elif kind == "decoded":
                    # Native SP/TP ranks may all decode the same logical output.
                    # Completion is the latest recorded replica, counted once.
                    completions[event["id"]] = max(
                        completions.get(event["id"], 0), event["unix_ns"]
                    )
                elif kind == "omni_batch" and rank == 0:
                    batches[str(event["batch"])] += 1
                elif kind == "monowire_scheduler" and rank == 0:
                    value = event["values"]
                    if value["event"] == "prefix_dispatched":
                        batches[str(len(value["requests"]))] += 1
                elif kind == "storage":
                    for device, size in event["unique_bytes"].items():
                        storage_peaks[device] = max(storage_peaks[device], size)
                elif kind == "queue":
                    for key in (
                        "active",
                        "pending",
                        "ready",
                        "inflight",
                        "accounted_resident_bytes",
                    ):
                        queue_peaks[key] = max(queue_peaks[key], event.get(key, 0))
        stored.append(dict(rank=rank, explicit_root_peak_bytes=dict(storage_peaks)))
        queues.append(dict(rank=rank, observed_queue_peaks=dict(queue_peaks)))
    start = min(r["start_unix_ns"] for r in ranks)
    for index, (_, timestamp) in enumerate(sorted(completions.items(), key=lambda x: x[1]), 1):
        if index == 1 or index % 16 == 0 or index == len(completions):
            progress.append(dict(completed=index, seconds_since_start=(timestamp - start) / 1e9))
    for rank in ranks:
        memory[rank["rank"]] = rank["sampled_peaks"]
    validated_path = path / "validated.json"
    validated = json.loads(validated_path.read_text()) if validated_path.exists() else None
    return dict(
        case=path.name,
        backend=case["backend"],
        status="complete" if validated else "unvalidated",
        workload_sha256=ranks[0]["workload_sha256"],
        result=validated,
        inclusive_host_seconds_by_rank=dict(ranges),
        current_stream_interval_seconds_by_rank=dict(cuda),
        batch_histogram=dict(batches),
        sampled_memory_peaks_by_rank=memory,
        explicit_storage_observations=stored,
        queue_observations=queues,
        completion_curve=progress,
        limitations=[
            "Host ranges overlap/nest and include asynchronous submission, not GPU busy time.",
            "CUDA stream intervals may include dependency waits and are diagnostic only.",
            "Storage snapshots cover explicit roots, exclude unseen C++/temporary allocations.",
            "Accounted resident-byte counters can be disabled; zero is not zero tensor residency.",
            "Per-rank memory peaks are not simultaneous and must not be summed.",
            "Wall clocks are not cross-rank causality calibration; use calibrated Nsight timelines.",
            "Synthetic content validates execution/finite outputs, not perceptual generation quality.",
        ],
    )


def compare(summaries):
    groups = defaultdict(lambda: defaultdict(list))
    for item in summaries:
        result = item.get("result")
        if item["status"] == "complete" and result and result["ranking_eligible"]:
            scope = next(key for key in ("job_wall_seconds", "launcher_wall_seconds", "seconds")
                         if key in result)
            groups[(item["workload_sha256"], scope)][item["backend"]].append(result[scope])
    comparisons = []
    for (digest, scope), backends in groups.items():
        row = dict(workload_sha256=digest, timing_scope=scope, backends={})
        for backend, times in backends.items():
            row["backends"][backend] = dict(
                repeats=len(times),
                median_seconds=statistics.median(times),
                min_seconds=min(times),
                max_seconds=max(times),
            )
        if {"monowire", "omni"} <= backends.keys():
            row["omni_seconds_over_monowire"] = statistics.median(
                backends["omni"]
            ) / statistics.median(backends["monowire"])
        comparisons.append(row)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    cases = sorted(p.parent for p in args.campaign.glob("*/case.json"))
    summaries = [summarize_case(path) for path in cases]
    report = dict(cases=summaries, comparisons=compare(summaries))
    destination = args.campaign / "analysis.json"
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(report=str(destination), comparisons=report["comparisons"]), indent=2))


if __name__ == "__main__":
    main()
