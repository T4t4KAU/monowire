"""Verify repository imports before loading native H3 and allocating GPU memory."""

import os
import runpy
from pathlib import Path

from runtime_support import record_worker_sources

if __name__ == "__main__":
    record_worker_sources(
        Path(os.environ["MONOWIRE_BENCH_REPO"]), Path(os.environ["PROFILE_OUTPUT"])
    )
    runpy.run_path(str(Path(__file__).with_name("bench.py")), run_name="__main__")
