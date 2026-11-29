"""Wrap each rank with Nsight, using unique output names and no shell expansion."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def profile_command(case_path, rank):
    case = json.loads(Path(case_path).read_text())
    worker = [sys.executable, "-m", "benchmark.video_production.worker", "--case", str(case_path)]
    prefix = str(Path(case_path).parent / f"{case['profiler']}-rank{rank}")
    if case["profiler"] == "nsys":
        return [
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--force-overwrite=false",
            "--output=" + prefix,
            *worker,
        ]
    return worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    args = parser.parse_args()
    command = profile_command(args.case, int(os.environ["RANK"]))
    # Same process group as torchrun: launcher timeout/cancellation kills the whole tree.
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
