"""Finite-job pipeline gaps and optional Nsight GPU activity, without causal overclaim.

Nsight schema: https://docs.nvidia.com/nsight-systems/AnalysisGuide/
Run on a campaign directory, or a suite containing several campaigns.
"""

import argparse
import json
import re
import sqlite3
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


def merge(intervals, window):
    result = []
    for start, end in sorted((max(a, window[0]), min(b, window[1])) for a, b in intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def complement(intervals, window):
    result, cursor = [], window[0]
    for start, end in merge(intervals, window):
        if start > cursor:
            result.append((cursor, start))
        cursor = end
    if cursor < window[1]:
        result.append((cursor, window[1]))
    return result


def duration(intervals, window):
    return sum(b - a for a, b in merge(intervals, window))


def activity_summary(kinds, window):
    compute = kinds.get("compute", [])
    nccl = kinds.get("nccl", [])
    memory = kinds.get("memory", [])
    c = duration(compute, window)
    cn = duration(compute + nccl, window)
    all_activity = duration(compute + nccl + memory, window)
    total = window[1] - window[0]
    return dict(
        window_ns=list(window),
        seconds=total / 1e9,
        compute_seconds=c / 1e9,
        nccl_without_compute_seconds=(cn - c) / 1e9,
        memory_without_compute_or_nccl_seconds=(all_activity - cn) / 1e9,
        no_recorded_gpu_activity_seconds=(total - all_activity) / 1e9,
        noncompute_fraction=(total - c) / total if total else None,
        note="Non-NCCL kernels are an activity proxy, not FLOPS or removable bubble.",
    )


def load_events(case):
    ranks = {}
    for path in sorted(case.glob("events-rank*.jsonl")):
        rank = int(re.search(r"rank(\d+)", path.name)[1])
        with path.open() as stream:
            ranks[rank] = [json.loads(line) for line in stream]
    return ranks


def windows(events, backend):
    """Lifecycle boundaries are observations, never a fixed percentage of runtime."""
    root = events.get(0, [])
    if backend == "monowire":
        names = defaultdict(list)
        for event in root:
            if event["event"] == "monowire_scheduler":
                names[event["values"]["event"]].append(event["monotonic_ns"])
        if not names["prefix_dispatched"] or not names["step_completed"] or not names["admitted"]:
            return {}, "Missing scheduler lifecycle events"
        start = min(names["prefix_dispatched"])
        first = min(names["step_completed"])
        last_admit = max(names["admitted"])
        end = max(names["step_completed"])
        definition = "fill ends at first completed DiT step; drain begins after last admission"
    else:
        calls = [
            e
            for e in root
            if e["event"] == "host_range" and e["name"] == "MiniMaxH3Pipeline/denoise_step"
        ]
        finished = [e["monotonic_ns"] for e in root if e["event"] == "decoded"]
        admitted = [e["monotonic_ns"] for e in root if e["event"] == "prepared"]
        if not calls or not finished or not admitted:
            return {}, "Missing native lifecycle events"
        start, first = min(e["start_ns"] for e in calls), min(finished)
        last_admit, end = max(admitted), max(finished)
        definition = "native request lifecycle, not PP: first denoise to last decoded output"
    result = {"whole": (start, end)}
    # Small finite jobs can drain before the first completion: no steady state exists.
    if last_admit <= first:
        result.update(fill=(start, min(first, end)), drain=(min(first, end), end))
        definition += "; admission exhausted before fill ended, no steady interval"
    else:
        result.update(fill=(start, first), steady=(first, last_admit), drain=(last_admit, end))
    return {k: v for k, v in result.items() if v[1] > v[0]}, definition


def gap_evidence(gaps, events, limit=20):
    waits = defaultdict(list)
    snapshots = []
    for event in events:
        if event["event"] == "host_range" and event.get("category") in {
            "input_wait",
            "capacity_wait",
            "send_submit",
            "communication",
            "scheduler",
            "encode",
            "decode",
            "prepare",
            "load",
        }:
            waits[event["category"]].append((event["start_ns"], event["end_ns"]))
        elif event["event"] in {"pipeline_queue_snapshot", "queue"}:
            snapshots.append(event)
    snapshots.sort(key=lambda x: x["monotonic_ns"])
    result = []
    for start, end in sorted(gaps, key=lambda x: x[1] - x[0], reverse=True)[:limit]:
        before = next((s for s in reversed(snapshots) if s["monotonic_ns"] <= start), None)
        result.append(
            dict(
                start_ns=start,
                end_ns=end,
                milliseconds=(end - start) / 1e6,
                overlapping_host_seconds={
                    k: duration(v, (start, end)) / 1e9
                    for k, v in waits.items()
                    if duration(v, (start, end))
                },
                preceding_queue_snapshot=before,
                snapshot_age_ms=(start - before["monotonic_ns"]) / 1e6 if before else None,
                attribution="correlated observations only; overlapping waits are not exclusive causes",
            )
        )
    return result


def read_nsys(path):
    """Map per-process Nsight timestamps to this host's monotonic clock using NVTX."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"StringIds", "NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL"} <= tables:
            raise ValueError("Nsight export lacks required NVTX/kernel tables")
        strings = dict(db.execute("SELECT id, value FROM StringIds"))
        offsets = []
        for row in db.execute("SELECT * FROM NVTX_EVENTS"):
            row = dict(row)
            name = row.get("text") or strings.get(row.get("textId"), "")
            match = re.search(r"\|span=(\d+)\|", name)
            if match:
                offsets.append(row["start"] - int(match[1]))
        if len(offsets) < 3:
            raise ValueError("Too few matched NVTX clock anchors")
        offset = statistics.median(offsets)
        spread = max(offsets) - min(offsets)
        if spread > 10_000_000:
            raise ValueError("NVTX clock alignment spread exceeds 10 ms")
        devices = defaultdict(lambda: defaultdict(list))
        for table, default in (
            ("CUPTI_ACTIVITY_KIND_KERNEL", "compute"),
            ("CUPTI_ACTIVITY_KIND_MEMCPY", "memory"),
            ("CUPTI_ACTIVITY_KIND_MEMSET", "memory"),
        ):
            if table not in tables:
                continue
            for row in db.execute(f'SELECT * FROM "{table}"'):
                row = dict(row)
                kind = default
                if default == "compute":
                    name = strings.get(row.get("shortName"), "") or strings.get(
                        row.get("demangledName"), ""
                    )
                    kind = "nccl" if "nccl" in name.lower() else "compute"
                devices[row["deviceId"]][kind].append((row["start"] - offset, row["end"] - offset))
        return devices, dict(
            anchors=len(offsets),
            offset_ns=offset,
            spread_ns=spread,
            max_clock_uncertainty_ns=spread,
            note="Same-host alignment only; no cross-node causal inference",
        )


def analyze_case(case, *, export=False):
    config = json.loads((case / "case.json").read_text())
    events = load_events(case)
    phases, definition = windows(events, config["backend"])
    workload = json.loads(Path(config["workload"]).read_text())
    from .workload import workload_summary

    result = dict(
        backend=config["backend"],
        workload=workload_summary(workload),
        lifecycle_definition=definition,
        windows_ns=phases,
        ranks={},
        limitations=[
            "Host dispatch gaps do not imply GPU idle time.",
            "NCCL activity includes waiting, not just transfer; classification uses kernel names.",
            "A trace of 64 requests cannot establish the bubble ratio of a 2048-request job.",
            "Sub-10ms gaps can still be smaller than clock alignment uncertainty.",
            "Snapshots are observations; ready/incoming does not guarantee CUDA readiness.",
        ],
    )
    root_events = events.get(0, [])
    result["execution_order"] = dict(
        submitted_ids=[row["id"] for row in workload["requests"]],
        native_prepared_ids=[e["request_id"] for e in root_events if e["event"] == "prepared"],
        monowire_admitted_ordinals=[
            e["values"]["request_id"]
            for e in root_events
            if e["event"] == "monowire_scheduler" and e["values"]["event"] == "admitted"
        ],
        note="MonoWire ordinals index the shuffled submitted_ids; native scheduling is unchanged.",
    )
    hostnames = {json.loads(p.read_text()).get("hostname") for p in case.glob("rank*.json")}
    same_host = len(hostnames) == 1 and None not in hostnames
    for rank, stream in events.items():
        dispatch = [
            (e["start_ns"], e["end_ns"])
            for e in stream
            if e["event"] == "host_range"
            and e["name"]
            in {
                "H3RequestAdapter/prepare_batch",
                "H3StageAdapter/compute",
                "MiniMaxH3Pipeline/denoise_step",
            }
        ]
        data = dict(host_dispatch={}, gpu={})
        result["ranks"][rank] = data
        if not same_host:
            data["error"] = "Missing or differing hostname; common cross-rank windows disabled"
            continue
        for name, window in phases.items():
            gaps = complement(dispatch, window)
            data["host_dispatch"][name] = dict(
                inclusive_dispatch_seconds=duration(dispatch, window) / 1e9,
                host_gap_seconds=sum(b - a for a, b in gaps) / 1e9,
                longest_gaps=gap_evidence(gaps, stream),
            )
        sqlite = case / f"nsys-rank{rank}.sqlite"
        report = case / f"nsys-rank{rank}.nsys-rep"
        try:
            if export and report.exists() and not sqlite.exists():
                with (case / f"nsys-export-rank{rank}.log").open("w") as log:
                    subprocess.run(
                        ["nsys", "export", "--type=sqlite", "--output=" + str(sqlite), str(report)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=600,
                    )
            if not sqlite.exists():
                data["gpu_status"] = "not_captured"
                continue
            devices, alignment = read_nsys(sqlite)
            data["alignment"] = alignment
            capture_start = [e["monotonic_ns"] for e in stream if e["event"] == "capture_start"]
            capture_end = [e["monotonic_ns"] for e in stream if e["event"] == "capture_end"]
            if not capture_start or not capture_end:
                raise ValueError("Capture boundary events missing; coverage unknown")
            for device, kinds in devices.items():
                data["gpu"][device] = {}
                for name, window in phases.items():
                    # Clip limited captures; do not label unobserved time as idle.
                    clipped = (max(window[0], min(capture_start)), min(window[1], max(capture_end)))
                    if clipped[1] <= clipped[0]:
                        continue
                    summary = activity_summary(kinds, clipped)
                    summary["full_lifecycle_window_captured"] = clipped == window
                    summary["longest_noncompute_gaps"] = gap_evidence(
                        complement(kinds.get("compute", []), clipped), stream
                    )
                    data["gpu"][device][name] = summary
            data["gpu_status"] = "analyzed"
        except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
            data["gpu_status"] = "unavailable"
            data["gpu_error"] = str(exc)
    (case / "bubble-analysis.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--export-nsys", action="store_true")
    args = parser.parse_args()
    reports = []
    for path in sorted(args.root.rglob("case.json")):
        try:
            value = analyze_case(path.parent, export=args.export_nsys)
            reports.append(
                dict(
                    case=str(path.parent),
                    backend=value["backend"],
                    report=str(path.parent / "bubble-analysis.json"),
                )
            )
        except (ValueError, OSError, KeyError) as exc:
            reports.append(dict(case=str(path.parent), error=str(exc)))
    (args.root / "bubble-index.json").write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
