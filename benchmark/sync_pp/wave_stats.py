"""Measure per-device activity gaps inside each completed physical batch."""

import argparse
import csv
import json
import sqlite3
from bisect import bisect_right
from pathlib import Path


def merge(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((start, end))
    return result


def measure(db, batch_count, stage_count):
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    label = "text"
    if "StringIds" in tables and "textId" in {r[1] for r in db.execute("pragma table_info(NVTX_EVENTS)")}:
        label = "coalesce(text, (select value from StringIds where id=textId))"
    waves = list(db.execute(f"SELECT start,end,{label} FROM NVTX_EVENTS WHERE {label} "
                            "LIKE 'sync_pp/batch/%' AND end IS NOT NULL ORDER BY start"))
    expected = [f"sync_pp/batch/{i}" for i in range(batch_count)]
    if [w[2] for w in waves] != expected:
        raise ValueError("Incomplete or unexpected batch NVTX ranges")
    ends = [w[1] for w in waves]
    activity = [{} for _ in waves]
    devices = set()
    for suffix in ("KERNEL", "MEMCPY", "MEMCPY2", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + suffix
        if table not in tables:
            continue
        for device, start, end in db.execute(f"SELECT deviceId,start,end FROM {table}"):
            i = bisect_right(ends, start)
            while i < len(waves) and waves[i][0] < end:
                lo, hi = max(start, waves[i][0]), min(end, ends[i])
                if lo < hi:
                    by_kind = activity[i].setdefault(device, {})
                    by_kind.setdefault(suffix, []).append((lo, hi))
                    if suffix == "KERNEL":
                        devices.add(device)
                i += 1
    if len(devices) != stage_count:
        raise ValueError(f"Expected kernel events on {stage_count} GPUs, saw {devices}")
    for (start, end, name), parts in zip(waves, activity, strict=True):
        for device in sorted(devices):
            kinds = parts.get(device, {})
            spans = merge([x for events in kinds.values() for x in events])
            if not kinds.get("KERNEL"):
                raise ValueError(f"Missing kernels on GPU {device} during {name}")
            busy = sum(b-a for a,b in spans)
            kernels = sum(b-a for a,b in merge(kinds["KERNEL"]))
            copies = sum(b-a for a,b in merge(kinds.get("MEMCPY", []) + kinds.get("MEMCPY2", [])))
            _, _, batch = name.split("/")
            yield dict(batch=batch, device=device, batch_ms=(end-start)/1e6,
                       kernel_ms=kernels/1e6, memcpy_ms=copies/1e6,
                       idle_fraction=1-busy/(end-start), leading_gap_ms=(spans[0][0]-start)/1e6,
                       internal_gap_ms=(spans[-1][1]-spans[0][0]-busy)/1e6,
                       trailing_gap_ms=(end-spans[-1][1])/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    traced = json.loads((directory / "profiled.json").read_text())
    ids = [request for batch in traced["physical_batches"] for request in batch]
    if ids != traced["decoded_ids"] or len(set(ids)) != 128 or traced["executed_request_steps"] != 1024:
        raise ValueError("Incomplete profiled execution")
    if (directory / "clean.json").exists():
        clean = json.loads((directory / "clean.json").read_text())
        for key in ("workload_sha256", "physical_batches", "layers", "decoded_ids", "executed_request_steps"):
            if clean[key] != traced[key]:
                raise ValueError(f"Clean and profiled runs differ in {key}")
    with sqlite3.connect(f"file:{directory / 'timeline.sqlite'}?mode=ro", uri=True) as db:
        rows = list(measure(db, len(traced["physical_batches"]), len(traced["layers"])))
    with (directory / "batch-gaps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
