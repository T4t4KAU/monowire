"""Check Nsight/driver compatibility with an isolated kernel, no model or distributed job.

python -m benchmark.video_production.check_tools --output /tmp/nsight-check
This writes tool logs/report metadata, never tensor values. Does not change drivers.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kernel", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.kernel:
        import torch

        x = torch.randn((512, 512), device="cuda")
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(3):
            x = x @ x
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    if args.output is None:
        parser.error("--output is required")
    args.output.mkdir(parents=True, exist_ok=False)
    statuses = {}
    for tool in ("nvidia-smi", "nsys", "ncu"):
        executable = shutil.which(tool)
        if executable is None:
            statuses[tool] = dict(available=False)
            continue
        result = subprocess.run(
            [executable, "--version"], text=True, capture_output=True, timeout=30
        )
        (args.output / f"{tool}-version.txt").write_text(result.stdout + result.stderr)
        statuses[tool] = dict(available=True, version_exit_code=result.returncode)
    if statuses["ncu"]["available"]:
        command = [
            "ncu",
            "--profile-from-start",
            "off",
            "--launch-count",
            "1",
            "--set",
            "basic",
            "--export",
            str(args.output / "kernel"),
            sys.executable,
            "-m",
            "benchmark.video_production.check_tools",
            "--kernel",
        ]
        with (args.output / "ncu-kernel.log").open("w") as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=log, timeout=120)
                text = (args.output / "ncu-kernel.log").read_text()
                statuses["ncu"].update(
                    kernel_exit_code=result.returncode,
                    captured=result.returncode == 0
                    and (args.output / "kernel.ncu-rep").is_file()
                    and "No kernels were profiled" not in text,
                )
            except subprocess.TimeoutExpired:
                statuses["ncu"].update(captured=False, error="timeout")
    (args.output / "status.json").write_text(json.dumps(statuses, indent=2))
    print(json.dumps(statuses, indent=2))


if __name__ == "__main__":
    main()
