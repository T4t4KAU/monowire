import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from graphlib import CycleError
from pathlib import Path

from monowire.graph import parse_graph


class ParserTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xml = self.root / "graph.xml"

    def load(self, body):
        self.xml.write_text(f'<graph version="1">{body}</graph>')
        return parse_graph(self.xml)

    def test_typed_forward_references_fork_and_join(self):
        graph = self.load("""
          <edge from="c" to="a.condition"/>
          <edge from="a.z" to="b.left"/><edge from="a.z" to="c1.left"/>
          <edge from="b.z" to="join.l"/><edge from="c1.z" to="join.r"/>
          <node id="join" op="compare"><input name="l" type="av"/><input name="r" type="av"/></node>
          <node id="b"><input name="left" type="av"/><output name="z" type="av"/></node>
          <node id="a" op="denoise"><input name="condition" type="embedding"/><output name="z" type="av"/></node>
          <node id="c1"><input name="left" type="av"/><output name="z" type="av"/></node>
          <resource id="c" type="embedding"/>
        """)
        self.assertEqual(
            graph.inspect(simulate=True),
            dict(
                nodes=4,
                external_resources=1,
                dependency_bindings=4,
                initially_ready=1,
                topological_waves=[1, 2, 1],
                simulated_completions=4,
            ),
        )
        pool = graph.make_pool({"c": "condition-handle"})
        self.assertEqual(pool.claim(0), ("a", {"condition": "condition-handle"}))
        pool.complete("a", {"a.z": "z-1"})
        self.assertEqual(pool.claim(0), ("b", {"left": "z-1"}))
        self.assertEqual(pool.claim(0), ("c1", {"left": "z-1"}))
        pool.complete("c1", {"c1.z": "z-3"})
        with self.assertRaises(TimeoutError):
            pool.claim(0)
        pool.complete("b", {"b.z": "z-2"})
        self.assertEqual(pool.claim(0), ("join", {"l": "z-2", "r": "z-3"}))
        self.assertEqual(pool.tasks["join"].operation, "compare")

    def test_invalid_typed_xml(self):
        base = '<node id="a"><input name="i" type="av"/><output name="o" type="av"/></node>'
        r = '<resource id="r" type="av"/>'
        e = '<edge from="r" to="a.i"/>'
        cases = [
            (base + r, "Unbound"),
            (base + r + e + e, "duplicate binding"),
            (base + r + r + e, "duplicate external"),
            (base + base, "duplicate node"),
            (base + r + e.replace('from="r"', 'from="undefined"'), "Unknown endpoint"),
            (base + r + e.replace("a.i", "a.typo"), "Unknown endpoint"),
            (base + r.replace('"av"', '"text"') + e, "Incompatible"),
            (base.replace('name="o"', 'name="i"'), "duplicate port"),
        ]
        for document, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                self.load(document)
        with self.assertRaises(CycleError):
            self.load(base + '<edge from="a.o" to="a.i"/>')
        with self.assertRaises(ET.ParseError):
            self.load("<node>")

    def test_manifest_edges_from_external_file(self):
        (self.root / "conditions").write_text(
            '{"condition_id":"c","reference_assets":[{"uri":"absent.png"}]}'
        )
        (self.root / "requests").write_text(
            "\n".join(
                json.dumps(
                    dict(request_id=k, condition_id="c", depends_on=["a"] if k == "b" else [])
                )
                for k in ("b", "a")
            )
        )
        edge = dict(
            source_request_id="a",
            target_request_id="b",
            overlap_frames=22,
            modalities=["video", "audio"],
            type="tail_latent",
        )
        body = '<inputs requests="requests" conditions="conditions" dependencies="edges"/>'
        (self.root / "edges").write_text(json.dumps(edge))
        self.assertEqual(self.load(body).inspect(simulate=True)["topological_waves"], [1, 1])
        (self.root / "edges").write_text(json.dumps(dict(edge, target_request_id="typo")))
        with self.assertRaisesRegex(ValueError, "Unknown request"):
            self.load(body)
        (self.root / "edges").write_text("")
        with self.assertRaisesRegex(ValueError, "inconsistent dependency"):
            self.load(body)

    def test_flat_workload_preserves_condition_and_order(self):
        c = dict(
            target_id="condition",
            prompt="p",
            reference_png="absent.png",
            image_size=[32, 32],
            frames=124,
            height=32,
            width=32,
            steps=8,
        )
        rows = [dict(c, id="b", seed=1), dict(c, id="a", seed=2)]

        def load():
            (self.root / "workload").write_text(
                json.dumps(dict(schema=1, image_recipe="reference-png-v1", requests=rows))
            )
            return self.load('<inputs workload="workload"/>')

        graph = load()
        self.assertEqual([t.id for t in graph.tasks], ["b", "a"])
        self.assertEqual(graph.inspect(simulate=True)["external_resources"], 1)
        rows[1]["prompt"] = "changed"
        with self.assertRaisesRegex(ValueError, "Inconsistent condition"):
            load()
