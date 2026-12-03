"""Workload identity, output lifetime, run validation and comparison regressions."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import weakref
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmark.video_production.analyze import compare, summarize_case
from benchmark.video_production.profile_worker import profile_command
from benchmark.video_production.run import validate_case
from benchmark.video_production.telemetry import Observer, device_memory_sample, tensor_metadata
from benchmark.video_production.workload import (
    build_workload,
    canonical_hash,
    make_image,
    sampling_for,
    validate_workload,
    workload_summary,
)

REPO = Path(__file__).resolve().parents[1]


class ProductionWorkload(unittest.TestCase):
    def test_default_job_is_2048_heterogeneous_candidates(self):
        job = build_workload()
        summary = workload_summary(job)
        self.assertEqual(
            (summary["requests"], summary["targets"], summary["images"], summary["templates"]),
            (2048, 512, 64, 16),
        )
        targets = defaultdict(list)
        for row in job["requests"]:
            targets[row["target_id"]].append(row)
        self.assertEqual(Counter(len(group) for group in targets.values()), {4: 512})
        self.assertEqual(summary["frames"], {"124": 1024, "175": 616, "243": 408})
        self.assertEqual(summary["prompt_words"], {"128": 684, "512": 684, "1536": 680})
        self.assertEqual(
            summary["image_sizes"],
            {"640x360": 512, "1280x720": 512, "1920x1080": 512, "768x1024": 512},
        )
        self.assertEqual(len({r["seed"] for r in job["requests"]}), 2048)
        self.assertEqual(canonical_hash(job), canonical_hash(build_workload()))
        self.assertNotEqual(canonical_hash(job), canonical_hash(build_workload(seed=43)))

    def test_rejects_nonmatching_candidate_and_invalid_frames(self):
        job = build_workload(images=1, templates_per_image=1)
        job["requests"][0]["prompt"] += " changed"
        with self.assertRaisesRegex(ValueError, "identical"):
            validate_workload(job)
        with self.assertRaisesRegex(ValueError, "aligned"):
            build_workload(frames=(125, 175, 243))

    def test_each_backend_gets_identical_image_and_per_request_sampling(self):
        rows = build_workload(images=2)["requests"]
        image = make_image(rows[0])
        self.assertEqual(image.tobytes(), make_image(rows[0]).tobytes())
        other = dict(rows[0], image_id=rows[0]["image_id"] + 1)
        self.assertNotEqual(image.tobytes(), make_image(other).tobytes())
        module = SimpleNamespace(OmniDiffusionSamplingParams=SimpleNamespace)
        with patch.dict(sys.modules, {"vllm_omni.inputs.data": module}):
            values = [sampling_for(row) for row in rows]
        self.assertEqual([v.seed for v in values], [r["seed"] for r in rows])
        self.assertEqual([v.num_frames for v in values], [r["frames"] for r in rows])
        self.assertEqual(len({v.num_frames for v in values}), 3)
        self.assertTrue(all(v.extra_args["sampler"] == "euler" for v in values))

    def test_prepare_and_dry_run_do_not_need_models_or_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "job.json"
            for command in (
                ["prepare", "--output", str(job)],
                [
                    "run",
                    "--workload",
                    str(job),
                    "--output",
                    str(root / "campaign"),
                    "--model",
                    str(root / "FL2VA"),
                    "--limit",
                    "32",
                    "--dry-run",
                ],
            ):
                result = subprocess.run(
                    [sys.executable, "-m", "benchmark.video_production.run", *command],
                    cwd=REPO,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            cases = list((root / "campaign").glob("*/case.json"))
            self.assertEqual(len(cases), 2)
            configs = [json.loads(p.read_text()) for p in cases]
            self.assertEqual(configs[0]["workload"], configs[1]["workload"])
            self.assertEqual(
                len(json.loads(Path(configs[0]["workload"]).read_text())["requests"]), 32
            )
            self.assertFalse(list(root.rglob("*.pt")))
            self.assertFalse(list(root.rglob("*.png")))
            self.assertFalse(list(root.rglob("*.mp4")))
            self.assertFalse((root / "campaign/status.json").exists())


class ProductionMemory(unittest.TestCase):
    def test_storage_roots_are_lazy_and_rate_limited(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = Observer(Path(directory), 0, interval=10)
            calls = []
            def roots():
                calls.append(1)
                return {"x": torch.ones(1)}
            try:
                observer.storage("model", roots_factory=roots)
                self.assertFalse(calls)
                observer.diagnostic = True
                observer.storage("model", roots_factory=roots)
                observer.storage("model", roots_factory=roots)
                self.assertEqual(calls, [1])
            finally:
                observer.close()

    def test_concurrent_upload_span_does_not_relabel_dispatch_events(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = Observer(Path(directory), 0)
            entered, resume = threading.Event(), threading.Event()

            def upload():
                with observer.span("upload", category="commit_probe"):
                    entered.set()
                    if not resume.wait(3):
                        return
                    observer.emit("upload_progress")

            worker = threading.Thread(target=upload, name="upload-test")
            try:
                with observer.span("dispatch", category="dit"):
                    worker.start()
                    self.assertTrue(entered.wait(1))
                    observer.emit("dispatch_progress")
                resume.set()
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(observer.phase, "initialize")
            finally:
                resume.set()
                worker.join(3)
                observer.close()
            events = [json.loads(line) for line in (Path(directory)/"events-rank0.jsonl").read_text().splitlines()]
            progress = {e["event"]: e for e in events if e["event"].endswith("_progress")}
            self.assertEqual(progress["dispatch_progress"]["phase"], "dit")
            self.assertEqual(progress["upload_progress"]["phase"], "commit_probe")
            self.assertNotEqual(progress["dispatch_progress"]["thread_id"], progress["upload_progress"]["thread_id"])

    def test_device_sample_preserves_unmatched_pids_without_attribution(self):
        nvml = SimpleNamespace(
            nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(used=900, total=1000),
            nvmlDeviceGetUUID=lambda _: b"GPU-test",
            nvmlDeviceGetUtilizationRates=lambda _: SimpleNamespace(gpu=70, memory=20),
            nvmlDeviceGetPowerUsage=lambda _: 120000)
        sample = device_memory_sample(nvml, "handle", [
            SimpleNamespace(pid=123, usedGpuMemory=800),
            SimpleNamespace(pid=456, usedGpuMemory=2**64-1)])
        self.assertEqual(sample["compute_processes"], [dict(pid=123, bytes=800), dict(pid=456, bytes=None)])
        self.assertEqual(sample["gpu_utilization_percent"], 70)
        self.assertNotIn("nvml_process_bytes", sample)

    def test_aliases_are_deduplicated_but_equal_copies_are_not(self):
        x = torch.ones(8)
        root = {"tensor": x, "view": x[:3], "copy": x.clone()}
        root["cycle"] = root
        summary = tensor_metadata(root)
        self.assertEqual(summary["unique_bytes"], {"cpu": 64})
        self.assertEqual(summary["storages"], 2)
        self.assertEqual(len(summary["tensors"]), 3)
        self.assertEqual(tensor_metadata(torch.empty(16, device="meta"))["unique_bytes"], {})


class NativeBackendContract(unittest.TestCase):
    def test_native_adapter_preserves_sampling_releases_state_and_handles_meta_outputs(self):
        from benchmark.video_production.omni_backend import run

        for owner, policy in ((True, "text-encoder"), (False, "legacy"), (True, "none")):
            with self.subTest(owner=owner, policy=policy), tempfile.TemporaryDirectory() as directory:
                rows = [
                    dict(
                        id="r0",
                        prompt="short",
                        seed=2,
                        frames=2,
                        height=4,
                        width=4,
                        image_id=0,
                        image_size=[8, 8],
                        steps=2,
                    ),
                    dict(
                        id="r1",
                        prompt="long text",
                        seed=3,
                        frames=3,
                        height=4,
                        width=4,
                        image_id=1,
                        image_size=[8, 8],
                        steps=2,
                    ),
                ]
                prepared, retired, created, shutdowns = [], [], [], []

                class Pipeline:
                    def parameters(self):
                        raise AssertionError("clean baseline traversed parameters")

                    def buffers(self):
                        raise AssertionError("clean baseline traversed buffers")

                    def _is_output_owner_rank(self):
                        return owner

                    def prepare_encode(self, state):
                        prepared.append(
                            (
                                state.request_id,
                                state.sampling.seed,
                                state.sampling.num_frames,
                                state.prompt["multi_modal_data"]["image"].size,
                            )
                        )
                        state.latents = torch.ones(1)
                        return state

                    def post_decode(self, state):
                        device = "cpu" if owner else "meta"
                        video = torch.zeros(
                            (1, state.sampling.num_frames, 4, 4, 3),
                            dtype=torch.uint8,
                            device=device,
                        )
                        audio = torch.ones(4, device=device)
                        created.append(weakref.ref(video))
                        return SimpleNamespace(output=(video, audio), error=None)

                class Scheduler:
                    def initialize(self, config):
                        self.requests = {}
                        self._running, self._waiting = [], []

                    def add_request(self, request):
                        self.requests[request.request_id] = request
                        self._waiting.append(request.request_id)
                        # Metadata only until worker preparation.
                        self_test.assertNotIn("multi_modal_data", request.prompt)

                    def schedule(self):
                        keys = list(self.requests)
                        return SimpleNamespace(
                            scheduled_request_ids=keys, requests=list(self.requests.values())
                        )

                    def update_from_output(self, scheduled, output):
                        return {key for key, item in output.values.items() if item.finished}

                    def pop_request_state(self, key):
                        del self.requests[key]
                        self._waiting.remove(key)

                class Worker:
                    def __init__(self, **kwargs):
                        self_test.assertEqual(
                            kwargs["od_config"].parallel_config.text_encoder_tp_size, 8
                        )
                        self_test.assertEqual(
                            kwargs["od_config"].parallel_config.vae_patch_parallel_size, 8
                        )
                        self_test.assertTrue(kwargs["od_config"].vae_use_tiling)
                        self_test.assertEqual(kwargs["od_config"].enable_cpu_offload, policy == "legacy")
                        self_test.assertEqual(kwargs["od_config"].diffusion_offload_config,
                                              {"mode": "module", "components": ["text_encoder"]} if policy == "text-encoder" else None)
                        self.vllm_config = object()
                        self.model_runner = SimpleNamespace(pipeline=Pipeline(), state_cache={})
                        self.model_runner.release_step_requests = self.release

                    def release(self, keys):
                        for key in keys:
                            self.model_runner.state_cache.pop(key)
                            retired.append(key)

                    def execute_stepwise(self, scheduled):
                        result = {}
                        for req in scheduled.requests:
                            state = self.model_runner.state_cache.get(req.request_id)
                            if state is None:
                                state = SimpleNamespace(
                                    request_id=req.request_id,
                                    prompt=req.prompt,
                                    sampling=req.sampling_params,
                                    step_index=0,
                                )
                                self.model_runner.pipeline.prepare_encode(state)
                                self.model_runner.state_cache[req.request_id] = state
                            state.step_index += 1
                            done = state.step_index == 2
                            output = self.model_runner.pipeline.post_decode(state) if done else None
                            result[req.request_id] = SimpleNamespace(finished=done, result=output)
                        return SimpleNamespace(values=result, get_request_output=result.get)

                    def shutdown(self):
                        shutdowns.append(True)

                self_test = self
                modules = {
                    "vllm.config": SimpleNamespace(
                        set_current_vllm_config=lambda *_: nullcontext()
                    ),
                    "vllm_omni.diffusion.data": SimpleNamespace(
                        DiffusionParallelConfig=SimpleNamespace,
                        OmniDiffusionConfig=SimpleNamespace(
                            from_kwargs=lambda **kw: SimpleNamespace(**kw)
                        ),
                    ),
                    "vllm_omni.diffusion.forward_context": SimpleNamespace(
                        set_forward_context=lambda **_: nullcontext()
                    ),
                    "vllm_omni.diffusion.request": SimpleNamespace(
                        OmniDiffusionRequest=SimpleNamespace
                    ),
                    "vllm_omni.diffusion.sched": SimpleNamespace(StepScheduler=Scheduler),
                    "vllm_omni.diffusion.worker.diffusion_worker": SimpleNamespace(
                        DiffusionWorker=Worker
                    ),
                    "vllm_omni.inputs.data": SimpleNamespace(
                        OmniDiffusionSamplingParams=SimpleNamespace
                    ),
                }
                observer = Observer(Path(directory), 0 if owner else 1)
                observer.span = lambda *a, **kw: nullcontext()
                options = SimpleNamespace(
                    model="FL2VA",
                    tp=8,
                    sp=1,
                    text_encoder_tp=8,
                    vae_patch_parallel=8,
                    vae_use_tiling=True,
                    omni_batch=2,
                    omni_cpu_offload=policy != "none",
                    omni_offload_policy=policy,
                )
                try:
                    with (
                        patch.dict(sys.modules, modules),
                        patch.dict(os.environ, RANK="0" if owner else "1", LOCAL_RANK="0"),
                        patch("torch.cuda.synchronize"),
                    ):
                        report = run(rows, options, observer)
                    self.assertEqual(report["completed"], 2)
                    self.assertEqual(prepared, [("r0", 2, 2, (8, 8)), ("r1", 3, 3, (8, 8))])
                    self.assertEqual(retired, ["r0", "r1"] if retired[0] == "r0" else ["r1", "r0"])
                    self.assertTrue(all(ref() is None for ref in created))
                    self.assertEqual(shutdowns, [True])
                    self.assertEqual(observer.completed, {"r0", "r1"} if owner else set())
                finally:
                    observer.close()

    def test_output_sink_retains_no_media_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = Observer(Path(directory), 0)
            try:
                video = torch.zeros((1, 2, 4, 4, 3), dtype=torch.uint8)
                audio = torch.ones((1, 16))
                reference = weakref.ref(video)
                expected = dict(frames=2, height=4, width=4, seed=7)
                summary = observer.consume("request", (video, audio), expected)
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    observer.consume("request", (video, audio), expected)
                del video, audio
                self.assertIsNone(reference())
                json.dumps(summary)
                saved = (Path(directory) / "events-rank0.jsonl").read_text()
                self.assertIn('"finite": true', saved)
                self.assertNotIn("tensor(", saved)
            finally:
                observer.close()

    def test_output_sink_rejects_nan_audio_and_wrong_video_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = Observer(Path(directory), 0)
            expected = dict(frames=2, height=4, width=4, seed=7)
            try:
                with self.assertRaisesRegex(ValueError, "audio"):
                    observer.consume(
                        "x",
                        (
                            torch.zeros((1, 2, 4, 4, 3), dtype=torch.uint8),
                            torch.tensor([float("nan")]),
                        ),
                        expected,
                    )
                with self.assertRaisesRegex(ValueError, "shape"):
                    observer.consume("x", (torch.zeros(1), torch.ones(1)), expected)
            finally:
                observer.close()


class MonoWireBackendContract(unittest.TestCase):
    def test_stream_uses_each_sampling_and_decoding_discards_before_next_output(self):
        from benchmark.video_production.monowire_backend import run

        rows = [
            dict(
                id="r0",
                seed=10,
                frames=2,
                height=4,
                width=4,
                steps=2,
                prompt="short",
                image_id=0,
                image_size=[8, 8],
            ),
            dict(
                id="r1",
                seed=11,
                frames=3,
                height=4,
                width=4,
                steps=2,
                prompt="a longer description",
                image_id=1,
                image_size=[8, 8],
            ),
        ]
        observed, decoded, video_refs, released, preprocessed = [], [], [], [], []

        class Transformer:
            def parameters(self):
                return []

            def buffers(self):
                return []

        class Runtime:
            def __init__(self, worker, config):
                self.pipeline = worker.model_runner.pipeline

            def close(self, **kwargs):
                released.append(True)

        class Engine:
            def __init__(self, runtime, config):
                self._scheduler = None

            async def stream(self, source):
                async for key, prompt, sampling in source:
                    observed.append((key, sampling.seed, sampling.num_frames))
                    yield SimpleNamespace(
                        request_id=key, error=None, output=SimpleNamespace(output={"latent": key})
                    )

        test = self

        from monowire.models.h3.phased import PhasedH3Engine

        class Phased(PhasedH3Engine):
            def __init__(self, model, **kwargs):
                super().__init__(model, **kwargs)
                self.rank, self.phase_events, self.config = 0, [], kwargs["config"]
                self.worker = SimpleNamespace(
                    od_config=None, device="cpu", model_runner=SimpleNamespace(pipeline=None)
                )

            def _load_decoder(self):
                return object()

            def _decode(self, items, sampling, *, decoder=None):
                if video_refs:
                    test.assertIsNone(video_refs[-1](), "Previous decoded video still retained")
                item = items[0]
                decoded.append((item.request_id, sampling.seed, sampling.num_frames))
                video = torch.zeros((1, sampling.num_frames, 4, 4, 3), dtype=torch.uint8)
                video_refs.append(weakref.ref(video))
                item.output.output = (video, torch.ones(4))
                return items

            def generate(self, prompts, sampling):
                prepared, inputs, tags = self._prepare(prompts, sampling)
                test.assertEqual(len(inputs), len(rows))
                test.assertEqual(self._window_slices, [(0, 1), (1, 2)])
                outputs = self._denoise([{"condition": i} for i in prompts], sampling)
                return self._decode(outputs, sampling)

            def close(self):
                pass

        class Loader:
            def __init__(self, *args, **kwargs):
                pass

            def load_model(self, **kwargs):
                return SimpleNamespace(transformer=Transformer())

        class Tokenizer:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

            def encode(self, text):
                return list(range(len(text.split())))

        class ImageProcessor:
            merge_size = 2

            def __call__(self, **kwargs):
                return dict(pixel_values=torch.ones(1, 3), image_grid_thw=torch.tensor([[1, 2, 2]]))

        def prepare(prompt, sampling):
            preprocessed.append((sampling.seed, sampling.num_frames))
            return SimpleNamespace(
                prompt=prompt["prompt"],
                condition_labels=[],
                video_timestamps=[],
                images=[prompt["multi_modal_data"]["image"]],
                media=SimpleNamespace(
                    task="fl2va",
                    num_frames=sampling.num_frames,
                    height=sampling.height,
                    width=sampling.width,
                ),
            )

        # Match the native required keyword-only API, including image-only calls.
        def presentation(
            tokenizer,
            *,
            prompt,
            task,
            condition_labels,
            image_grid_thw,
            video_grid_thw,
            video_timestamps,
            merge_size,
        ):
            return torch.tensor(tokenizer.encode(prompt)), torch.ones(len(tokenizer.encode(prompt)))

        modules = {
            "vllm.config": SimpleNamespace(LoadConfig=object),
            "vllm_omni.diffusion.model_loader.diffusers_loader": SimpleNamespace(
                DiffusersPipelineLoader=Loader
            ),
            "vllm_omni.inputs.data": SimpleNamespace(OmniDiffusionSamplingParams=SimpleNamespace),
            "transformers": SimpleNamespace(
                Qwen2TokenizerFast=Tokenizer,
                Qwen3VLProcessor=SimpleNamespace(
                    from_pretrained=lambda *a, **kw: SimpleNamespace(
                        image_processor=ImageProcessor()
                    )
                ),
            ),
            "vllm_omni.model_executor.models.minimax_h3.encoder_processing": SimpleNamespace(
                prepare_encoder_inputs=prepare
            ),
            "vllm_omni.model_executor.models.minimax_h3.preprocessing": SimpleNamespace(
                build_minimax_h3_presentation=presentation
            ),
        }
        options = SimpleNamespace(
            model="FL2VA",
            world_size=1,
            active=2,
            monowire_batch=1,
            queue_policy="count",
            layers=[50],
            receive_prefetch=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            observer = Observer(Path(directory), 0)
            observer.span = lambda *a, **kw: nullcontext()
            try:
                with (
                    patch.dict(sys.modules, modules),
                    patch("monowire.models.h3.phased.PhasedH3Engine", Phased),
                    patch("monowire.models.h3.runtime.H3Runtime", Runtime),
                    patch("monowire.continuous_engine.ContinuousEngine", Engine),
                    patch("monowire.models.h3.validation.validate_runtime"),
                ):
                    result = run(rows, options, observer)
                self.assertEqual(observed, [("0", 10, 2), ("1", 11, 3)])
                self.assertEqual(decoded, observed)
                self.assertEqual(preprocessed, [(10, 2), (11, 3)])
                self.assertEqual(result["completed"], 2)
                self.assertTrue(all(ref() is None for ref in video_refs))
                self.assertEqual(released, [True])
            finally:
                observer.close()


class ProductionValidation(unittest.TestCase):
    def fixture(self, root, backend="monowire"):
        job = build_workload(images=1, templates_per_image=1, candidates=2, steps=2)
        case = dict(backend=backend, world_size=2, diagnostic=False, profiler="none")
        (root / "case.json").write_text(json.dumps(case))
        ids = [r["id"] for r in job["requests"]]
        for rank in range(2):
            report = dict(
                rank=rank,
                status="complete",
                workload_sha256=canonical_hash(job),
                local_decoded_ids=(
                    [ids[rank]] if backend == "monowire" else ids if rank == 0 else []
                ),
                seconds=10,
                sampled_peaks={},
                capture_finished=False,
                start_unix_ns=0,
            )
            (root / f"rank{rank}.json").write_text(json.dumps(report))
        events = []
        for step in range(2):
            if backend == "monowire":
                events.append(
                    dict(
                        rank=0,
                        event="monowire_scheduler",
                        values=dict(
                            event="prefix_dispatched", requests=[[str(i), step] for i in range(2)]
                        ),
                    )
                )
            else:
                events.append(
                    dict(
                        rank=0,
                        event="host_range",
                        name="MiniMaxH3Pipeline/denoise_step",
                        ids=ids,
                        steps=[step, step],
                        start_ns=0,
                        end_ns=100,
                    )
                )
        (root / "events-rank0.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return case, job

    def test_both_backends_validate_actual_steps(self):
        for backend in ("monowire", "omni"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                case, job = self.fixture(root, backend)
                result = validate_case(root, case, job)
                self.assertEqual(result["executed_request_steps"], 4)
                path = root / "events-rank0.jsonl"
                path.write_text(path.read_text().splitlines()[0] + "\n")
                with self.assertRaisesRegex(RuntimeError, "steps"):
                    validate_case(root, case, job)

    def test_duplicate_dp_outputs_fail_even_if_union_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case, job = self.fixture(root)
            path = root / "rank1.json"
            report = json.loads(path.read_text())
            report["local_decoded_ids"].append(job["requests"][0]["id"])
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(RuntimeError, "duplicated"):
                validate_case(root, case, job)

    def test_diagnostic_and_mismatched_workloads_do_not_get_speedup(self):
        summaries = [
            dict(
                status="complete",
                backend="monowire",
                workload_sha256="a",
                result=dict(ranking_eligible=True, seconds=10),
            ),
            dict(
                status="complete",
                backend="omni",
                workload_sha256="b",
                result=dict(ranking_eligible=True, seconds=20),
            ),
            dict(
                status="complete",
                backend="omni",
                workload_sha256="a",
                result=dict(ranking_eligible=False, seconds=30),
            ),
        ]
        self.assertTrue(all("omni_seconds_over_monowire" not in row for row in compare(summaries)))
        summaries[1]["workload_sha256"] = "a"
        self.assertEqual(compare(summaries)[0]["omni_seconds_over_monowire"], 2)

    def test_comparison_uses_launcher_wall_and_does_not_mix_timing_scopes(self):
        summaries = [dict(status="complete", backend=backend, workload_sha256="same",
                          result=dict(ranking_eligible=True, seconds=worker,
                                      launcher_wall_seconds=wall))
                     for backend, worker, wall in (("monowire", 10, 20), ("omni", 20, 30))]
        result = compare(summaries)
        self.assertEqual(result[0]["omni_seconds_over_monowire"], 1.5)
        self.assertEqual(result[0]["timing_scope"], "launcher_wall_seconds")
        for item, seconds in zip(summaries, (25, 50)):
            item["result"]["job_wall_seconds"] = seconds
        self.assertEqual(compare(summaries)[0]["omni_seconds_over_monowire"], 2)
        self.assertEqual(compare(summaries)[0]["timing_scope"], "job_wall_seconds")
        for item in summaries:
            del item["result"]["job_wall_seconds"]
        del summaries[1]["result"]["launcher_wall_seconds"]
        self.assertTrue(all("omni_seconds_over_monowire" not in row for row in compare(summaries)))

    def test_analyzer_requires_validation_and_keeps_each_rank_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case, job = self.fixture(root)
            self.assertEqual(summarize_case(root)["status"], "unvalidated")
            (root / "validated.json").write_text(json.dumps(validate_case(root, case, job)))
            report = summarize_case(root)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["batch_histogram"], {"2": 2})
            self.assertEqual(set(report["sampled_memory_peaks_by_rank"]), {0, 1})

    def test_nsys_names_are_rank_specific_and_argv_preserves_spaces(self):
        with tempfile.TemporaryDirectory(prefix="video job ") as directory:
            path = Path(directory) / "case.json"
            path.write_text(json.dumps(dict(profiler="nsys")))
            first, second = profile_command(path, 0), profile_command(path, 1)
            self.assertIn("--capture-range=cudaProfilerApi", first)
            self.assertNotEqual(first, second)
            self.assertEqual(first[-1], str(path))


if __name__ == "__main__":
    unittest.main()
