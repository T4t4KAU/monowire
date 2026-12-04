"""Load a finite job and compile typed resource dependencies from XML."""

import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

from .pool import ReadyPool, Task


def _index(path, key):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                name = row[key]
                if not isinstance(name, str) or not name or name in rows:
                    raise ValueError(f"Invalid or duplicate {key} {name!r} in {path}")
                rows[name] = row
    return rows


def _workload(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != 1 or data.get("image_recipe") != "reference-png-v1":
        raise ValueError("Expected a v1 reference-png workload")
    conditions, requests = {}, {}
    for row in data["requests"]:
        key, cid = row["id"], row["target_id"]
        if not key or not cid or key in requests:
            raise ValueError(f"Invalid request {key!r} or condition {cid!r}")
        condition = {k: row[k] for k in ("prompt", "height", "width", "frames", "image_size")}
        condition.update(
            condition_id=cid,
            task_hint="fl2va",
            num_inference_steps=row["steps"],
            reference_assets=[{"type": "image", "uri": row["reference_png"]}],
        )
        if conditions.setdefault(cid, condition) != condition:
            raise ValueError(f"Inconsistent condition for target {cid}")
        requests[key] = dict(request_id=key, condition_id=cid, seed=row["seed"])
    return conditions, requests


def _output_key(key):
    """Validate a manifest path independently of the chosen job directory."""
    path = Path(os.path.normpath(key))
    if path.is_absolute():
        raise ValueError(f"Expected a job-relative output: {key}")
    if not path.parts or path.parts[0] == ".." or "\0" in os.fspath(key):
        raise ValueError(f"Output outside job directory: {key}")
    top = path.parts[0]
    if top in {"_graph", "results.json"} or re.fullmatch(r"dit-rank-[0-9]+\.jsonl", top):
        raise ValueError(f"Reserved job output: {key}")
    return path


def output_path(root, key):
    path = (root / _output_key(key)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Output outside job directory: {key}")
    # A symlink inside the real job directory can point at an internal artifact.
    _output_key(path.relative_to(root))
    return path


@dataclass
class GraphPlan:
    conditions: dict
    requests: dict
    parents: dict
    overlaps: dict
    root: Path
    sampling: dict

    @classmethod
    def load(cls, xml):
        path = Path(xml).resolve()
        return cls.from_element(ET.parse(path).getroot(), path)

    @classmethod
    def from_element(cls, graph, path):
        if graph.tag != "graph" or graph.get("version") != "1":
            raise ValueError("Expected <graph version='1'>")
        inputs = graph.findall("inputs")
        if len(inputs) != 1 or len(graph.findall("sampling")) > 1:
            raise ValueError("Expected one inputs element and at most one sampling element")
        for child in graph:
            if child.tag not in {"inputs", "sampling", "request", "edge"}:
                raise ValueError(f"Unknown graph element {child.tag}")
        config = inputs[0].attrib
        if "workload" in config:
            if {"conditions", "requests"} & config.keys():
                raise ValueError("Choose either workload or the two JSONL manifests")
            conditions, manifest = _workload(path.parent / config["workload"])
        else:
            conditions = _index(path.parent / config["conditions"], "condition_id")
            manifest = _index(path.parent / config["requests"], "request_id")
        sampling = graph.find("sampling")
        defaults = {k: int(v) for k, v in sampling.attrib.items()} if sampling is not None else {}
        if defaults.keys() - {"steps", "frames", "height", "width"} or any(
            v <= 0 for v in defaults.values()
        ):
            raise ValueError("Invalid graph sampling override")
        aliases = {}
        requests = {}
        for node in graph.findall("request"):
            ref, alias = node.attrib["ref"], node.attrib["id"]
            if not alias.strip():
                raise ValueError("Empty request alias")
            if ref not in manifest or alias in aliases or ref in requests:
                raise ValueError(f"Unknown or duplicate graph request {ref}")
            aliases[alias] = ref
            requests[ref] = manifest[ref]
        if not requests:
            requests = manifest
            aliases = {key: key for key in requests}
        if not requests:
            raise ValueError("Empty request manifest")
        parents, overlaps = {}, {}

        def connect(source, target, overlap):
            if source not in requests or target not in requests or target in parents:
                raise ValueError(f"Invalid history binding {source} -> {target}")
            if type(overlap) is not int or overlap <= 0:
                raise ValueError("overlap_frames must be a positive integer")
            parents[target], overlaps[target] = source, overlap

        for edge in graph.findall("edge"):
            src, _, out = edge.attrib["from"].rpartition(".")
            dst, _, inp = edge.attrib["to"].rpartition(".")
            if src not in aliases or dst not in aliases or (out, inp) != ("tail_av", "history_av"):
                raise ValueError(f"Invalid port or node in edge {edge.attrib}")
            connect(aliases[src], aliases[dst], int(edge.get("overlap_frames", "22")))
        if "dependencies" in config:
            with (path.parent / config["dependencies"]).open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    edge = json.loads(line)
                    if any(
                        edge[k] not in manifest for k in ("source_request_id", "target_request_id")
                    ):
                        raise ValueError(f"Unknown request in dependency {edge}")
                    if edge["target_request_id"] in requests:
                        if edge["type"] != "tail_latent" or set(edge["modalities"]) != {
                            "video",
                            "audio",
                        }:
                            raise ValueError(f"Unsupported dependency {edge}")
                        connect(
                            edge["source_request_id"],
                            edge["target_request_id"],
                            edge["overlap_frames"],
                        )
        outputs = set()
        directories = set()
        for key, row in requests.items():
            cid = row["condition_id"]
            if cid not in conditions:
                raise ValueError(f"Missing condition {cid} for {key}")
            if row.get("depends_on") and set(row["depends_on"]) != {parents.get(key)}:
                raise ValueError(f"Missing or inconsistent dependency for {key}")
            for kind, default in (
                ("output_latent_key", f"latents/{key}"),
                ("output_video_key", f"videos/{key}.mp4"),
            ):
                target = _output_key(row.get(kind, default))
                if target in outputs:
                    raise ValueError(f"Duplicate output {target}")
                if target in directories or any(parent in outputs for parent in target.parents):
                    raise ValueError(f"Output file conflicts with a directory: {target}")
                outputs.add(target)
                directories.update(target.parents)
        TopologicalSorter({k: [parents[k]] if k in parents else [] for k in requests}).prepare()
        return cls(
            conditions,
            requests,
            parents,
            overlaps,
            (path.parent / config.get("asset_root", ".")).resolve(),
            defaults,
        )

    def tasks(self):
        for key, row in self.requests.items():
            inputs = {"condition": "condition/" + row["condition_id"]}
            if key in self.parents:
                inputs["history_av"] = "latent/" + self.parents[key]
            yield Task(key, inputs, ("latent/" + key,), "denoise")

    def pool(self, conditions, event=None):
        return ReadyPool(self.tasks(), {"condition/" + k: v for k, v in conditions.items()}, event)
