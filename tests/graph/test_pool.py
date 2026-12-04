import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from graphlib import CycleError
from pathlib import Path

from monowire.graph import GraphPlan, ReadyPool, Task
from monowire.graph.plan import output_path
from monowire.graph.storage import atomic_file


class GraphTests(unittest.TestCase):
    def test_fanout_join_wait_idempotence(self):
        pool = ReadyPool(
            [
                Task("a", {}, ("a.out",)),
                Task("b", {"history": "a.out"}, ("b.out",)),
                Task("c", {"history": "a.out"}, ("c.out",)),
                Task("d", {"left": "b.out", "right": "c.out"}, ("d.out",)),
            ]
        )
        self.assertEqual(pool.claim(), ("a", {}))
        with self.assertRaises(TimeoutError):
            pool.claim(timeout=0.001)
        with ThreadPoolExecutor(2) as workers:
            waiting = [workers.submit(pool.claim, 2) for _ in range(2)]
            pool.complete("a", {"a.out": "same-read-only-handle"})
            pool.complete("a", {"a.out": "same-read-only-handle"})
            results = sorted(f.result() for f in waiting)
            self.assertEqual(
                results, [(k, {"history": "same-read-only-handle"}) for k in ("b", "c")]
            )
        pool.complete("c", {"c.out": "right"})
        with self.assertRaises(TimeoutError):
            pool.claim(timeout=0)
        pool.complete("b", {"b.out": "left"})
        self.assertEqual(pool.claim(), ("d", {"left": "left", "right": "right"}))
        pool.complete("d", {"d.out": "final"})
        self.assertIsNone(pool.claim())

    def test_claim_filters_operations_and_wakes_for_matching_work(self):
        pool = ReadyPool(
            [
                Task("decode", {}, ("preview",), "decode"),
                Task("a", {}, ("latent",), "denoise"),
                Task("b", {"history": "latent"}, (), "denoise"),
            ]
        )
        task = pool.claim(0, operations={"denoise"})
        self.assertEqual(task, Task("a", {}, ("latent",), "denoise"))
        with self.assertRaises(TimeoutError):
            pool.claim(0, operations="denoise")
        with ThreadPoolExecutor(1) as workers:
            future = workers.submit(pool.claim, 2, operations="denoise")
            pool.complete("a", {"latent": "saved"})
            self.assertEqual(future.result(), Task("b", {"history": "saved"}, (), "denoise"))
        pool.complete("b", {})
        self.assertEqual(
            pool.claim(0, operations="decode"), Task("decode", {}, ("preview",), "decode")
        )
        pool.complete("decode", {"preview": "video"})
        self.assertIsNone(pool.claim(0, operations="denoise"))

    def test_output_namespace_and_file_directory_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c").write_text('{"condition_id":"used"}\n{"condition_id":"unused"}')
            xml = root / "job.xml"
            xml.write_text('<graph version="1"><inputs conditions="c" requests="r"/></graph>')
            for latent, video in (
                ("results.json", "x"),
                ("a/../_graph/condition-0.pt", "x"),
                ("dit-rank-2.jsonl/clip", "x"),
                ("/job/a", "x"),
                ("../job/latent", "x"),
                ("x", "video/../../job/clip.mp4"),
                ("latents/a", "videos/../latents/a"),
                ("x", "x/y"),
                ("x/y", "x"),
                ("x", "x"),
            ):
                with self.subTest(latent=latent, video=video):
                    row = dict(
                        request_id="a",
                        condition_id="used",
                        output_latent_key=latent,
                        output_video_key=video,
                    )
                    (root / "r").write_text(json.dumps(row))
                    with self.assertRaises(ValueError):
                        GraphPlan.load(xml)
            (root / "r").write_text('{"request_id":"a","condition_id":"used"}')
            self.assertEqual(set(GraphPlan.load(xml).conditions), {"used", "unused"})

    def test_output_paths_in_actual_job_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            self.assertEqual(output_path(root, "work/../latents/a"), root / "latents/a")
            (root / "internal").symlink_to(root / "_graph")
            (root / "outside").symlink_to(root.parent)
            for key in ("../run/a", "internal/condition-0.pt", "outside/a"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    output_path(root, key)

    def test_failure_wakes_waiter(self):
        pool = ReadyPool([Task("a", {}, ("a",)), Task("b", {"x": "a"}, ("b",))])
        pool.claim()
        with ThreadPoolExecutor(1) as workers:
            future = workers.submit(pool.claim)
            pool.abort("producer a failed")
            with self.assertRaisesRegex(RuntimeError, "blocked tasks: b"):
                future.result(timeout=2)

    def test_xml_checks_and_atomic_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c").write_text('{"condition_id":"c","prompt":"hello"}\n')
            (root / "r").write_text(
                "\n".join(
                    json.dumps(dict(request_id=k, condition_id="c", seed=1)) for k in ("r1", "r2")
                )
            )

            def load(*edges):
                xml = root / "job.xml"
                xml.write_text(
                    '<graph version="1"><inputs conditions="c" requests="r"/>'
                    '<request id="a" ref="r1"/><request id="b" ref="r2"/>'
                    + "".join(f'<edge from="{src}" to="{dst}"/>' for src, dst in edges)
                    + "</graph>"
                )
                return GraphPlan.load(xml)

            self.assertEqual(load(("a.tail_av", "b.history_av")).parents, {"r2": "r1"})
            with self.assertRaises(CycleError):
                load(("a.tail_av", "b.history_av"), ("b.tail_av", "a.history_av"))
            with self.assertRaises(ValueError):
                load(("a.invalid", "b.history_av"))
            with self.assertRaises(ValueError):
                load(("a.tail_av", "unknown.history_av"))
            with self.assertRaises(OSError), atomic_file(root / "result") as out:
                out.write(b"incomplete")
                raise OSError("disk full")
            self.assertFalse((root / "result").exists())
