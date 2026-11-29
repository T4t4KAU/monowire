"""Execution dynamics experiments: batching, scheduling, and memory residency.

Launch sequential eight-GPU cases; outputs never modify the source tree.
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

from runtime_support import source_environment, stop_process_group, termination_requests
from workload_policy import WorkloadPolicy


def cases_for(suite, *, residency=None):
    if residency and suite != "residency":
        raise ValueError("Workload overrides require --suite residency")

    def case(name, mode="alternating", target=0, n=192, steps=8, **extra):
        return dict(
            id=name,
            mode=mode,
            target_ms=target,
            requests=n,
            steps=steps,
            active=32,
            bs=1 if target == 0 else 32,
            diagnostic=False,
            lengths=[1024, 4096, 16384],
            **extra,
        )

    if suite == "gpucheck":
        cases = cases_for("smoke")
        c = case("gpucheck-diag-target800", target=800, n=24, steps=4)
        c["diagnostic"] = True
        cases.append(c)
        return cases

    if suite == "residency":
        # Explicit diagnostic only; never part of the timing/validation campaigns.
        c = case("residency", mode="uniform", n=64, steps=4, residency_probe=True)
        c.update(lengths=[16384], diagnostic=True)
        c.update(residency or {})
        if any(c[key] < 1 for key in ("requests", "steps", "active", "bs")):
            raise ValueError("Requests, steps, active and batch size must be positive")
        if not c["lengths"] or any(length < 1 for length in c["lengths"]):
            raise ValueError("Sequence lengths must be positive")
        if len(set(c["lengths"])) != len(c["lengths"]):
            raise ValueError("Sequence lengths must be distinct to keep request IDs unique")
        if c["mode"] not in {"uniform", "alternating", "grouped"}:
            raise ValueError("Unsupported request order")
        if c["mode"] == "uniform" and len(c["lengths"]) != 1:
            raise ValueError("Uniform mode requires one length; use alternating or grouped")
        if c["requests"] % len(c["lengths"]):
            raise ValueError("Requests must be divisible by the number of lengths")
        if c["bs"] > c["active"]:
            raise ValueError("Batch size must not exceed active requests")
        if not math.isfinite(c["target_ms"]) or c["target_ms"] < 0:
            raise ValueError("Target milliseconds must be finite and nonnegative")
        if c["bs"] > 1 and c["target_ms"] == 0:
            raise ValueError("Batch size > 1 requires --target-ms > 0 for workload-aware batching")
        return [c]

    if suite == "smoke":
        return [
            case(f"smoke-target{target}", target=target, n=24, steps=2) for target in (200, 800)
        ]
    if suite != "campaign":
        raise ValueError(f"Unknown suite: {suite}")
    cases = cases_for("smoke")
    for repeat in range(1, 4):
        targets = [50, 100, 200, 400, 800, 1600]
        random.Random(21 + repeat).shuffle(targets)
        cases.extend(case(f"work-target{target}-r{repeat}", target=target) for target in targets)
    for target in (50, 200, 800, 1600):
        c = case(f"diag-target{target}", target=target)
        c["diagnostic"] = True
        cases.append(c)
    for target in (800, 1600):
        c = case(f"active64-target{target}", target=target)
        c.update(active=64, bs=64)
        cases.append(c)
    return cases


def validate(out, case):
    ranks = [json.loads((out / f"rank{i}.json").read_text()) for i in range(8)]
    root = ranks[0]
    assert root["completed_steps"] == case["requests"] * case["steps"]
    assert len(root["summaries"]) == case["requests"]
    assert len({x["id"] for x in root["summaries"]}) == case["requests"]
    assert all(
        x["steps"] == case["steps"]
        and x["summary"][-1] == 1
        and all(math.isfinite(v) for v in x["summary"])
        for x in root["summaries"]
    )
    assert all(x["backend"] == "FLASH_ATTN" for x in ranks)
    policy = WorkloadPolicy(case["target_ms"])
    for rank in ranks[1:]:
        for event in rank["stage_events"]:
            if event["time"] < rank["start"]:
                continue
            lengths = [route[2] for route in event["routes"]]
            if case["target_ms"] == 0:
                assert len(lengths) == 1
            elif len(lengths) > 1:
                assert sum(lengths) <= policy.max_tokens
                assert policy.predicted_ms(lengths) <= case["target_ms"] + 1e-6
    # Cross-order checksum comparison only for identical BS1 request workloads.
    for previous in out.parent.glob("*/rank0.json"):
        if previous.parent == out:
            continue
        ref = json.loads(previous.read_text())
        if case["target_ms"] == ref["case"]["target_ms"] == 0 and all(
            case[k] == ref["case"][k] for k in ("requests", "steps", "lengths")
        ):
            assert {x["id"]: x["summary"] for x in root["summaries"]} == {
                x["id"]: x["summary"] for x in ref["summaries"]
            }, "BS1 checksum mismatch"
    return dict(
        id=case["id"],
        seconds=root["seconds"],
        rank0_peak_gib=root["peak_allocated"] / 2**30,
        all_rank_peak_gib=[r["peak_allocated"] / 2**30 for r in ranks],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suite",
        choices=["smoke", "campaign", "gpucheck", "residency"],
        default="smoke",
    )
    parser.add_argument("--timeout", type=int, default=2400)
    workload = parser.add_argument_group("residency workload overrides (other suites unchanged)")
    workload.add_argument("--requests", type=int, help="Default: 64")
    workload.add_argument("--lengths", type=int, nargs="+", help="Sequence lengths; default: 16384")
    workload.add_argument(
        "--mode",
        choices=["uniform", "alternating", "grouped"],
        help="Default: uniform; grouped runs longest lengths first",
    )
    workload.add_argument("--steps", type=int, help="Default: 4")
    workload.add_argument("--active", type=int, help="Default: 32")
    workload.add_argument("--batch-size", dest="bs", type=int, help="Batch cap; default: 1")
    workload.add_argument("--target-ms", type=float, help="Batch work budget; default: 0 (BS1)")
    args = parser.parse_args()
    overrides = {
        key: getattr(args, key)
        for key in ("requests", "lengths", "mode", "steps", "active", "bs", "target_ms")
        if getattr(args, key) is not None
    }
    try:
        cases = cases_for(args.suite, residency=overrides)
    except ValueError as error:
        parser.error(str(error))
    if not (args.weights / "model.safetensors.index.json").is_file():
        parser.error("--weights must contain model.safetensors.index.json")
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "queue.json").write_text(json.dumps(cases, indent=2))
    sources = [
        *root.glob("*.py"),
        root / "cost-model.json",
        *(root.parents[1] / "src/monowire").rglob("*.py"),
    ]
    (output / "manifest.json").write_text(
        json.dumps(
            {
                str(p.relative_to(root.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
            indent=2,
        )
    )
    status = dict(state="running", completed=[], running=None, total=len(cases))

    def save():
        status["updated_at_unix"] = time.time()
        temporary = output / "status.tmp"
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(output / "status.json")

    with termination_requests() as termination:
        save()
        try:
            for case in cases:
                if termination:
                    raise InterruptedError(f"Received signal {termination[-1]}")
                out = output / "results" / case["id"]
                out.mkdir(parents=True)
                status["running"] = case["id"]
                save()
                env = source_environment(root.parents[1])
                env.update(
                    PROFILE_OUTPUT=str(out),
                    CASE_CONFIG=json.dumps(case),
                    H3_WEIGHTS=str(args.weights.resolve()),
                    OMP_NUM_THREADS="1",
                    VLLM_ATTENTION_BACKEND="FLASH_ATTN",
                )
                with (out / "run.log").open("w") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "torch.distributed.run",
                            "--standalone",
                            "--nproc_per_node=8",
                            str(root / "worker.py"),
                        ],
                        env=env,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                    deadline = time.monotonic() + args.timeout
                    try:
                        while process.poll() is None:
                            if termination:
                                raise InterruptedError(f"Received signal {termination[-1]}")
                            if time.monotonic() > deadline:
                                raise TimeoutError(f"{case['id']} timed out")
                            # Stop the whole group on a rank's OOM instead of waiting for peers.
                            if "out of memory" in (out / "run.log").read_text().lower():
                                raise RuntimeError(f"{case['id']} CUDA OOM; see run.log")
                            time.sleep(2)
                    finally:
                        stop_process_group(process)
                (out / "exit-code").write_text(str(process.returncode))
                if termination:
                    raise InterruptedError(f"Received signal {termination[-1]}")
                if process.returncode:
                    raise RuntimeError(f"{case['id']} exited {process.returncode}")
                result = validate(out, case)
                (out / "validated.json").write_text(json.dumps(result, indent=2))
                status["completed"].append(result)
                save()
            status.update(state="complete", running=None)
        except BaseException as error:
            status.update(state="failed", error=str(error))
            raise
        finally:
            save()


if __name__ == "__main__":
    main()
