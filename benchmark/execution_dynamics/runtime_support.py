"""Source provenance and shutdown helpers for benchmark workers/controllers."""

import importlib
import json
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


def source_environment(repo, environ=None):
    env = dict(os.environ if environ is None else environ)
    source = str((repo / "src").resolve())
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = source + (os.pathsep + previous if previous else "")
    env["MONOWIRE_BENCH_REPO"] = str(repo.resolve())
    return env


def loaded_sources(repo):
    source = (repo / "src").resolve()
    sys.path.insert(0, str(source))
    origins = {}
    for name in (
        "monowire",
        "monowire.continuous",
        "monowire.transport",
        "monowire.models.h3.adapter",
    ):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(source / "monowire"):
            raise RuntimeError(f"{name} loaded outside benchmark repository: {path}")
        origins[name] = dict(path=str(path))
    return origins


@contextmanager
def termination_requests():
    # A flag avoids interrupting Popen before its returned PID has been recorded.
    received = []

    def handle(signum, frame):
        received.append(signum)

    previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield received
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def stop_process_group(process):
    # Kill the isolated group even if torchrun itself has already exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def record_worker_sources(repo, output):
    origins = loaded_sources(repo)
    (output / f"sources-rank{os.environ['RANK']}.json").write_text(json.dumps(origins, indent=2))
