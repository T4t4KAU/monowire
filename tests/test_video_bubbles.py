import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from benchmark.video_production.bubbles import (
    activity_summary,
    analyze_case,
    complement,
    read_nsys,
    windows,
)
from benchmark.video_production.workload import build_workload, workload_summary


class Bubbles(unittest.TestCase):
    def test_overlapping_activity_is_not_double_counted(self):
        report = activity_summary(
            {"compute": [(0, 4), (2, 5)], "nccl": [(3, 7)], "memory": [(6, 8)]}, (0, 10)
        )
        self.assertEqual(report["noncompute_fraction"], 0.5)
        self.assertEqual(report["nccl_without_compute_seconds"], 2e-9)
        self.assertEqual(report["memory_without_compute_or_nccl_seconds"], 1e-9)
        self.assertEqual(report["no_recorded_gpu_activity_seconds"], 2e-9)
        self.assertEqual(complement([(0, 4), (2, 5), (8, 12)], (0, 10)), [(5, 8)])

    def test_lifecycle_boundaries_and_no_steady_small_job(self):
        def event(name, timestamp):
            return dict(event="monowire_scheduler", values={"event": name}, monotonic_ns=timestamp)

        root = [
            event("prefix_dispatched", 10),
            event("step_completed", 20),
            event("admitted", 30),
            event("step_completed", 40),
        ]
        phases, _ = windows({0: root}, "monowire")
        self.assertEqual(phases["steady"], (20, 30))
        root[2]["monotonic_ns"] = 15
        phases, note = windows({0: root}, "monowire")
        self.assertNotIn("steady", phases)
        self.assertIn("no steady", note)

    def test_nsys_alignment_and_kernel_name_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE StringIds (id INTEGER, value TEXT);
                    INSERT INTO StringIds VALUES (1, 'gemm'), (2, 'ncclKernel');
                    CREATE TABLE NVTX_EVENTS (start INTEGER, text TEXT, textId INTEGER);
                    INSERT INTO NVTX_EVENTS VALUES
                        (1010, 'compute|span=10|requests=[]', NULL),
                        (1020, 'compute|span=20|requests=[]', NULL),
                        (1030, 'compute|span=30|requests=[]', NULL);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                        (start INTEGER, end INTEGER, deviceId INTEGER, shortName INTEGER);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                        (1010, 1020, 0, 1), (1015, 1030, 0, 2);
                """)
            devices, alignment = read_nsys(path)
            self.assertEqual(devices[0]["compute"], [(10, 20)])
            self.assertEqual(devices[0]["nccl"], [(15, 30)])
            self.assertEqual(alignment["spread_ns"], 0)
            with sqlite3.connect(path) as db:
                db.execute("UPDATE NVTX_EVENTS SET start = start + 20000000 WHERE start=1030")
            with self.assertRaisesRegex(ValueError, "10 ms"):
                read_nsys(path)

    def test_no_gpu_trace_is_not_zero_bubble(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            workload = path / "workload.json"
            workload.write_text(json.dumps(build_workload(images=1, templates_per_image=1)))
            (path / "case.json").write_text(
                json.dumps({"backend": "monowire", "workload": str(workload)})
            )
            (path / "rank0.json").write_text(json.dumps({"hostname": "same-host"}))
            events = [
                dict(
                    event="monowire_scheduler",
                    values={"event": name, "request_id": "0"},
                    monotonic_ns=t,
                )
                for name, t in [("prefix_dispatched", 10), ("admitted", 11), ("step_completed", 30)]
            ]
            (path / "events-rank0.jsonl").write_text("\n".join(json.dumps(e) for e in events))
            report = analyze_case(path)
            self.assertEqual(report["ranks"][0]["gpu_status"], "not_captured")
            self.assertEqual(report["ranks"][0]["gpu"], {})

    def test_shared_submission_order_is_shuffled_and_auditable(self):
        job = build_workload()
        rows = job["requests"]
        self.assertNotEqual([r["id"] for r in rows], sorted(r["id"] for r in rows))
        summary = workload_summary(job)
        self.assertGreater(summary["adjacent_frame_changes"], 1000)
        self.assertGreater(summary["adjacent_text_class_changes"], 1000)
        reversed_job = dict(job, requests=list(reversed(rows)))
        self.assertNotEqual(
            summary["submission_order_sha256"],
            workload_summary(reversed_job)["submission_order_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
