"""Freeze the first 128 requests of the deterministic 2048 x 8 FL2VA workload."""

import argparse
import json
from pathlib import Path

from benchmark.video_production.workload import build_workload, validate_workload, workload_summary


def prepare(directory):
    workload = build_workload(seed=42, steps=8)
    workload["requests"] = workload["requests"][:128]
    validate_workload(workload)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "requests.json").write_text(json.dumps(workload, ensure_ascii=False))
    summary = workload_summary(workload)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(prepare(parser.parse_args().directory), indent=2))
