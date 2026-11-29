"""One torchrun rank; invoked by run.py, never directly with handcrafted env."""

import argparse
import json
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

from .telemetry import Observer
from .workload import canonical_hash, validate_workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    options = SimpleNamespace(**case)
    output = args.case.parent
    workload = json.loads(Path(options.workload).read_text())
    validate_workload(workload)
    rows = workload["requests"]
    rank = int(os.environ["RANK"])
    os.environ["MONOWIRE_H3_PP"] = "1" if options.backend == "monowire" else "0"
    # Explicit registration is used by MonoWire; prevent entry-point surprises on baseline.
    os.environ["VLLM_PLUGINS"] = "monowire_h3" if options.backend == "monowire" else ""
    import torch

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    observer = Observer(
        output,
        rank,
        diagnostic=options.diagnostic,
        interval=options.sample_interval,
        capture_phase=options.capture_phase,
        capture_skip=options.capture_skip,
        capture_count=options.capture_count,
        nvtx=options.profiler != "none",
    )
    report = dict(
        rank=rank,
        backend=options.backend,
        status="running",
        diagnostic=options.diagnostic,
        profiler=options.profiler,
        workload_sha256=canonical_hash(workload),
        expected_requests=len(rows),
        scope="end-to-end; decoded tensors discarded",
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        pid=os.getpid(),
        hostname=platform.node(),
        start_unix_ns=time.time_ns(),
    )
    start = time.monotonic()
    try:
        observer.start()
        from .instrumentation import instrument

        if options.backend == "monowire":
            from .monowire_backend import run
        else:
            from .omni_backend import run
        with (
            instrument(observer, monowire=options.backend == "monowire"),
            observer.span("workload", category="job"),
        ):
            report["backend_result"] = run(rows, options, observer)
        report.update(status="complete", seconds=time.monotonic() - start)
    except BaseException as exc:
        report.update(status="failed", seconds=time.monotonic() - start, error=repr(exc))
        raise
    finally:
        try:
            observer.close()
        finally:
            report.update(
                local_decoded_ids=sorted(observer.completed),
                sampled_peaks=dict(observer.peaks),
                capture_calls=observer.capture_calls,
                capture_finished=observer.capture_finished,
            )
            (output / f"rank{rank}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
