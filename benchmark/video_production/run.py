"""Construct and run heterogeneous video jobs. Launch cases serially on one GPU group.

Examples (from the repository root):
  python -m benchmark.video_production.run prepare --output /tmp/video-job.json
  python -m benchmark.video_production.run run --workload /tmp/video-job.json \
    --output /tmp/video-smoke --model /models/FL2VA --limit 32 --backend both
  python -m benchmark.video_production.run run --workload /tmp/video-job.json \
    --output /tmp/video-full --model /models/FL2VA --backend both --repeats 3
  python -m benchmark.video_production.run run --workload /tmp/video-job.json \
    --output /tmp/video-trace --model /models/FL2VA --limit 64 --backend both \
    --profiler nsys --capture-skip 10 --capture-count 20

No video, audio, conditions, latents or model tensors are saved. Only workload
metadata, metrics, logs and profiler traces are written. No background automation.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmark.execution_dynamics.runtime_support import stop_process_group, termination_requests
from monowire.update_config import add_update_arguments

from .workload import build_workload, validate_workload, workload_summary

REPO = Path(__file__).resolve().parents[2]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def source_manifest():
    frozen = REPO / "source-provenance.json"
    if frozen.is_file() and not (REPO / ".git").exists():
        provenance = json.loads(frozen.read_text())
    else:
        provenance = dict(
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip(),
            diff=subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True),
        )
    files = [*Path(__file__).resolve().parent.glob("*.py"), *(REPO / "src/monowire").rglob("*.py")]
    upstream = REPO / "third_party/vllm-omni/vllm_omni"
    for subdir in (
        "diffusion/models/minimax_h3",
        "model_executor/models/minimax_h3",
        "diffusion/sched",
        "diffusion/worker",
        "diffusion/offloader",
    ):
        files.extend((upstream / subdir).rglob("*.py"))
    return dict(
        **provenance,
        files={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        note="Provenance only; hashes are not a launch gate",
    )


def validate_case(output, case, workload):
    reports = [
        json.loads((output / f"rank{i}.json").read_text()) for i in range(case["world_size"])
    ]
    expected = {r["id"] for r in workload["requests"]}
    digest = workload_summary(workload)["sha256"]
    if any(r["status"] != "complete" or r["workload_sha256"] != digest for r in reports):
        raise RuntimeError("Incomplete run or workload mismatch")
    local_ids = [r["local_decoded_ids"] for r in reports]
    if case["backend"] == "monowire":
        flat = [key for values in local_ids for key in values]
        if len(flat) != len(expected) or set(flat) != expected:
            raise RuntimeError("MonoWire decoded output missing/duplicated across ranks")
    elif set(local_ids[0]) != expected or len(local_ids[0]) != len(expected) or any(local_ids[1:]):
        raise RuntimeError("Native rank-0 output validation incomplete or duplicate output owner")
    # Actual executed request steps, not predicted cost or scheduler admission counts.
    seen_steps = {r["id"]: [] for r in workload["requests"]}
    replicas = case.get("dit_replicas", 1) if case["backend"] == "monowire" else 1
    for ingress in range(0, case["world_size"], case["world_size"] // replicas):
        with (output / f"events-rank{ingress}.jsonl").open() as stream:
            for line in stream:
                event = json.loads(line)
                pairs = []
                if case["backend"] == "monowire" and event["event"] == "monowire_scheduler":
                    value = event["values"]
                    if value["event"] == "prefix_dispatched":
                        pairs = [
                            (workload["requests"][int(key)]["id"], step)
                            for key, step in value["requests"]
                        ]
                elif case["backend"] == "omni" and event["event"] == "host_range":
                    if event["name"] == "MiniMaxH3Pipeline/denoise_step":
                        pairs = zip(event["ids"], event["steps"], strict=True)
                for key, step in pairs:
                    seen_steps[key].append(step)
    for row in workload["requests"]:
        if sorted(seen_steps[row["id"]]) != list(range(row["steps"])):
            raise RuntimeError(f"Missing/duplicate denoising steps: {row['id']}")
    seconds = max(r["seconds"] for r in reports)
    capture_complete = all(r["capture_finished"] for r in reports)
    return dict(
        backend=case["backend"],
        requests=len(expected),
        seconds=seconds,
        videos_per_hour=len(expected) * 3600 / seconds,
        ranking_eligible=not case["diagnostic"] and case["profiler"] == "none",
        peaks_by_rank=[r["sampled_peaks"] for r in reports],
        executed_request_steps=sum(len(steps) for steps in seen_steps.values()),
        capture_finished_by_rank=[r["capture_finished"] for r in reports],
        profiler_window_complete=capture_complete if case["profiler"] != "none" else None,
        profiler_warning=(
            "Requested profiling window was not completed on every rank; "
            "inspect capture counts and reduce skip/count before interpreting traces"
            if case["profiler"] != "none" and not capture_complete
            else None
        ),
    )


def parser():
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = result.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser(
        "prepare", help="Write deterministic metadata only; no GPU/model required"
    )
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--images", type=int, default=64)
    prepare.add_argument("--templates-per-image", type=int, default=8)
    prepare.add_argument("--candidates", type=int, default=4)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--steps", type=int, default=20)
    prepare.add_argument("--frames", nargs=3, type=int, default=[124, 175, 243])
    launch = sub.add_parser("run")
    add_update_arguments(launch)
    launch.set_defaults(update_location=None, update_kernel=None)
    launch.add_argument("--workload", type=Path, required=True)
    launch.add_argument("--output", type=Path, required=True)
    launch.add_argument("--model", type=Path, required=True)
    launch.add_argument("--backend", choices=["monowire", "omni", "both"], default="both")
    launch.add_argument(
        "--limit", type=int, default=0, help="Common shuffled prefix; 0 uses the entire job"
    )
    launch.add_argument("--repeats", type=int, default=1)
    launch.add_argument("--world-size", type=int, default=8)
    launch.add_argument("--encoder-replicas", type=int, default=1)
    launch.add_argument("--dit-replicas", type=int, default=1)
    launch.add_argument("--layers", type=int, nargs="+", default=[6, 7, 7, 6, 6, 6, 6, 6])
    launch.add_argument("--active", type=int, default=32, help="MonoWire logical Active")
    launch.add_argument("--monowire-batch", type=int, default=1)
    launch.add_argument("--omni-batch", type=int, default=8, help="Native max_num_seqs")
    launch.add_argument("--tp", type=int, default=4)
    launch.add_argument("--sp", type=int, default=2)
    launch.add_argument(
        "--text-encoder-tp",
        type=int,
        default=1,
        help="Native Qwen encoder TP, independent of DiT TP/SP",
    )
    launch.add_argument(
        "--vae-patch-parallel",
        type=int,
        default=1,
        help="Native H3 VAE tile parallelism: 1 or world size",
    )
    launch.add_argument("--vae-use-tiling", action=argparse.BooleanOptionalAction, default=False)
    launch.add_argument("--omni-offload-policy", choices=["text-encoder", "legacy"], default="text-encoder",
                        help="With CPU offload, select text encoder only or the legacy full topology")
    launch.add_argument("--omni-cpu-offload", action=argparse.BooleanOptionalAction, default=True)
    launch.add_argument("--queue-policy", choices=["count", "ring", "pool"], default="count")
    launch.add_argument("--buffer-size", type=int, default=2, help="MonoWire count queue depth")
    launch.add_argument("--cost-bucket-ms", type=int, default=0,
                        help="Dispatch ready DiT B1 steps by descending cost bucket within each window (0 disables)")
    launch.add_argument("--receive-prefetch", type=int, default=2)
    launch.add_argument("--diagnostic", action="store_true")
    launch.add_argument("--warmup-updates", action="store_true",
                        help="Preload workload-shaped tail fused kernels; included in job time")
    launch.add_argument("--sample-interval", type=float, default=1.0)
    launch.add_argument("--profiler", choices=["none", "nsys"], default="none")
    launch.add_argument(
        "--capture-phase", choices=["dit", "encode", "decode", "load", "job"], default="dit"
    )
    launch.add_argument("--capture-skip", type=int, default=50)
    launch.add_argument("--capture-count", type=int, default=100)
    launch.add_argument("--timeout", type=float, default=86400, help="Seconds per case")
    launch.add_argument(
        "--dry-run", action="store_true", help="Write plan/commands, do not start workers"
    )
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "run":
        if args.update_location is None:
            args.update_location = "ingress" if args.backend == "omni" else "tail"
        if args.update_kernel is None:
            args.update_kernel = "fused" if args.update_location == "tail" else "reference"
        if args.update_location == "tail":
            for key, budget in (("state_gpu_bytes", 4 << 30), ("state_cpu_bytes", 32 << 30),
                                ("state_pinned_bytes", 256 << 20)):
                if getattr(args, key) is None:
                    setattr(args, key, budget)
    if args.command == "prepare":
        workload = build_workload(
            images=args.images,
            templates_per_image=args.templates_per_image,
            candidates=args.candidates,
            seed=args.seed,
            steps=args.steps,
            frames=tuple(args.frames),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(workload, stream, indent=2)
        print(json.dumps(workload_summary(workload), indent=2))
        return
    if (
        min(
            args.repeats,
            args.world_size,
            args.active,
            args.monowire_batch,
            args.omni_batch,
            args.tp,
            args.sp,
            args.receive_prefetch,
            args.buffer_size,
            args.capture_count,
        )
        < 1
    ):
        cli.error("Counts must be positive")
    if args.limit < 0 or args.capture_skip < 0 or args.sample_interval <= 0 or args.timeout <= 0:
        cli.error("Invalid limit, sampling interval, timeout or capture skip")
    if args.backend in {"monowire", "both"}:
        from monowire.continuous import ContinuousConfig
        from monowire.update_config import update_options

        try:
            ContinuousConfig(args.active, args.monowire_batch, args.monowire_batch,
                             cost_bucket_ms=args.cost_bucket_ms, **update_options(args))
        except ValueError as error:
            cli.error(str(error))
        if (args.encoder_replicas < 1 or args.world_size % args.encoder_replicas
                or (args.encoder_replicas > 1 and args.world_size // args.encoder_replicas < 2)):
            cli.error("Encoder replicas must split the workers into equal PP groups of at least two")
        if args.dit_replicas < 1 or len(args.layers) * args.dit_replicas != args.world_size or sum(args.layers) != 50 or min(args.layers) < 1:
            cli.error("MonoWire requires a positive 50-layer partition over all workers")
        if args.active % args.dit_replicas or args.monowire_batch > args.active // args.dit_replicas:
            cli.error("Active must divide evenly across replicas and fit a local batch")
        if args.queue_policy != "count" and args.monowire_batch != 1:
            cli.error("ring/pool currently require BS1")
    if args.backend in {"omni", "both"} and args.tp * args.sp != args.world_size:
        cli.error("Native TP × Ulysses SP must equal world size")
    if args.backend in {"omni", "both"} and (
        args.text_encoder_tp not in (1, 2, 4, 8) or args.text_encoder_tp > args.world_size
    ):
        cli.error("Text encoder TP must be 1, 2, 4 or 8 and fit within world size")
    if args.backend in {"omni", "both"} and args.vae_patch_parallel not in (1, args.world_size):
        cli.error("H3 VAE patch parallelism must be 1 or world size")
    if not args.dry_run:
        if args.model.name != "FL2VA" or not (args.model / "model_index.json").is_file():
            cli.error("--model must be a local native FL2VA partition")
        if args.profiler != "none" and shutil.which(args.profiler) is None:
            cli.error(f"{args.profiler} is not on PATH")
    workload = json.loads(args.workload.read_text())
    validate_workload(workload)
    if args.limit:
        if args.limit > len(workload["requests"]):
            cli.error("--limit exceeds the workload")
        workload["requests"] = workload["requests"][: args.limit]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "workload.json", workload)
    write_json(output / "manifest.json", source_manifest())
    cases, commands = [], []
    for repeat in range(args.repeats):
        backends = ["monowire", "omni"] if args.backend == "both" else [args.backend]
        random.Random(42 + repeat).shuffle(backends)
        for backend in backends:
            case = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            }
            case.update(
                backend=backend,
                omni_offload_policy=args.omni_offload_policy if args.omni_cpu_offload else "none",
                workload=str(output / "workload.json"),
                model=str(args.model.resolve()),
                diagnostic=args.diagnostic or args.profiler != "none",
                repeat=repeat + 1,
            )
            case_dir = output / f"{backend}-r{repeat + 1}"
            case_dir.mkdir()
            write_json(case_dir / "case.json", case)
            module = "worker" if args.profiler == "none" else "profile_worker"
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={args.world_size}",
                "--module",
                "benchmark.video_production." + module,
                "--case",
                str(case_dir / "case.json"),
            ]
            cases.append((case_dir, case))
            commands.append(command)
    write_json(
        output / "plan.json",
        dict(
            workload=workload_summary(workload),
            commands=commands,
            scope="fresh-process full generation, no saved media",
            warmup=False,
            fused_update_warmup=args.warmup_updates,
            diagnostic=args.diagnostic or args.profiler != "none",
        ),
    )
    if args.dry_run:
        print(json.dumps(dict(state="planned", output=str(output), commands=commands), indent=2))
        return
    env = dict(os.environ)
    paths = [str(REPO), str(REPO / "src"), str(REPO / "third_party/vllm-omni")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(
        PYTHONPATH=os.pathsep.join(paths), OMP_NUM_THREADS="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN"
    )
    status = dict(state="running", completed=[], running=None)
    with termination_requests() as termination:
        try:
            for (case_dir, case), command in zip(cases, commands, strict=True):
                if termination:
                    raise InterruptedError(f"Signal {termination[-1]}")
                status["running"] = case_dir.name
                write_json(output / "status.json", status)
                with (case_dir / "run.log").open("w") as log:
                    launcher_start = time.monotonic()
                    process = subprocess.Popen(
                        command, cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True
                    )
                    deadline = time.monotonic() + args.timeout
                    try:
                        while process.poll() is None:
                            if termination:
                                raise InterruptedError(f"Signal {termination[-1]}")
                            if time.monotonic() > deadline:
                                raise TimeoutError(f"{case_dir.name} exceeded timeout")
                            if (
                                "out of memory"
                                in (case_dir / "run.log").read_text(errors="replace").lower()
                            ):
                                raise RuntimeError(
                                    f"{case_dir.name} OOM; see {case_dir / 'run.log'}"
                                )
                            time.sleep(1)
                    finally:
                        stop_process_group(process)
                    launcher_seconds = time.monotonic() - launcher_start
                if process.returncode:
                    raise RuntimeError(f"{case_dir.name} failed; see {case_dir / 'run.log'}")
                validation = validate_case(case_dir, case, workload)
                validation.update(
                    launcher_wall_seconds=launcher_seconds,
                    launcher_videos_per_hour=len(workload["requests"]) * 3600 / launcher_seconds,
                    primary_timing_scope="torchrun launch through process exit; includes worker startup and cleanup",
                )
                write_json(case_dir / "validated.json", validation)
                status["completed"].append(case_dir.name)
                write_json(output / "status.json", status)
            status.update(state="complete", running=None)
        except BaseException as exc:
            status.update(state="cancelled" if termination else "failed", error=repr(exc))
            raise
        finally:
            write_json(output / "status.json", status)


if __name__ == "__main__":
    main()
