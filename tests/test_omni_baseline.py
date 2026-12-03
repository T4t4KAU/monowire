import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from benchmark.video_production.run import parser
from benchmark.video_production.run import build_workload

SCRIPT = Path(__file__).resolve().parents[1] / "benchmark/run_omni_4090.sh"


class OmniBaselineTests(unittest.TestCase):
    base = ["run", "--model", ".", "--output", ".", "--workload", "job.json"]

    ada = SCRIPT.with_name("run_omni_6000ada.sh")

    def test_fixed_4090(self):
        self.check_plan(SCRIPT, [], 1, "legacy")

    def test_6000ada(self):
        for batch in range(1, 5):
            flags = [] if batch == 1 else ["--omni-batch", str(batch)]
            if batch == 4:
                flags = ["--omni-batch=4"]
            with self.subTest(batch=batch):
                self.check_plan(self.ada, flags, batch, "none")

    def test_6000ada_invalid_options(self):
        for flag in ("--omni-batch=5", "--omni-batch", "--no-omni-cpu-offload",
                     "--omni-cpu-offload", "--omni-offload-policy=legacy"):
            with self.subTest(flag=flag):
                result = subprocess.run([self.ada, flag], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertRegex(result.stderr, "fixed by this benchmark|batch must be")

    def check_plan(self, script, flags, batch, policy):
        with tempfile.TemporaryDirectory() as cwd:
            root = Path(cwd)
            job = build_workload(images=1, templates_per_image=1, candidates=1,
                                 seed=42, steps=8, frames=(124, 175, 243))
            (root / "job.json").write_text(json.dumps(job))
            subprocess.run([script, *flags, "--workload", "job.json", "--model", ".",
                            "--output", "test run", "--dry-run"], cwd=cwd,
                           env=dict(os.environ, PYTHON=sys.executable), check=True,
                           stdout=subprocess.DEVNULL)
            a = SimpleNamespace(**json.loads((root / "test run/omni-r1/case.json").read_text()))
        self.assertEqual((a.backend, a.world_size, a.tp, a.sp, a.omni_batch,
                          a.text_encoder_tp, a.vae_patch_parallel, a.vae_use_tiling,
                          a.omni_cpu_offload, a.omni_offload_policy),
                         ("omni", 8, 4, 2, batch, 8, 8, True, policy != "none", policy))

    def test_conflicting_options(self):
        for flag in (["--no-omni-cpu-offload"], ["--omni-batch", "4"],
                     ["--omni-offload-policy", "text-encoder"]):
            with self.subTest(flag=flag):
                result = subprocess.run([SCRIPT, *flag], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("fixed by this benchmark", result.stderr)

    def test_existing_defaults(self):
        a = parser().parse_args(self.base)
        self.assertEqual((a.backend, a.omni_offload_policy), ("both", "text-encoder"))
