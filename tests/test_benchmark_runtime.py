"""Real process termination and stale-import regression checks, without GPUs."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmark/execution_dynamics"
sys.path.insert(0, str(BENCH))


class BenchmarkRuntime(unittest.TestCase):
    def test_stale_pythonpath_is_overridden_and_sources_recorded(self):
        from runtime_support import source_environment

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stale = root / "monowire"
            stale.mkdir()
            (stale / "__init__.py").write_text('raise RuntimeError("STALE SOURCE")')
            env = source_environment(REPO, {**os.environ, "PYTHONPATH": str(root), "RANK": "0"})
            code = (
                "import json,sys; from pathlib import Path; "
                f"sys.path.insert(0,{str(BENCH)!r}); "
                "from runtime_support import record_worker_sources; "
                f"record_worker_sources(Path({str(REPO)!r}), Path({str(root)!r}))"
            )
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            origins = json.loads((root / "sources-rank0.json").read_text())
            self.assertEqual(
                origins["monowire.continuous"], {"path": str(REPO / "src/monowire/continuous.py")}
            )
            self.assertFalse((root / "manifest.json").exists())

    def test_sigterm_marks_failure_and_terminates_worker_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "weights"
            weights.mkdir()
            (weights / "model.safetensors.index.json").write_text("{}")
            worker = root / "fake_worker.py"
            pidfile = root / "worker.pid"
            worker.write_text(
                f"import os,time; from pathlib import Path; "
                f"Path({str(pidfile)!r}).write_text(str(os.getpid())); "
                "time.sleep(60)"
            )
            driver = root / "driver.py"
            driver.write_text(
                f"import sys; sys.path.insert(0,{str(BENCH)!r}); import run; "
                "original=run.subprocess.Popen; "
                f"run.subprocess.Popen=lambda cmd,**kw: original([sys.executable,{str(worker)!r}],**kw); "
                "run.main()"
            )
            output = root / "output"
            process = subprocess.Popen(
                [sys.executable, str(driver), "--weights", str(weights), "--output", str(output)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            worker_pid = None
            try:
                deadline = time.monotonic() + 15
                while (
                    not pidfile.exists() and process.poll() is None and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                self.assertTrue(pidfile.exists())
                worker_pid = int(pidfile.read_text())
                process.send_signal(signal.SIGTERM)
                _, stderr = process.communicate(timeout=20)
                self.assertNotEqual(process.returncode, 0)
                status = json.loads((output / "status.json").read_text())
                self.assertEqual(status["state"], "failed", stderr)
                self.assertIn("Received signal", status["error"])
                with self.assertRaises(ProcessLookupError):
                    os.kill(worker_pid, 0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                if worker_pid:
                    try:
                        os.killpg(worker_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
