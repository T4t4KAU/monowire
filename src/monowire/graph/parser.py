"""Compile external XML into resource bindings without creating a model or touching media."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

from .plan import GraphPlan
from .pool import ReadyPool, Task


@dataclass
class ResourceGraph:
    tasks: tuple[Task, ...]
    external: tuple[str, ...]

    def __post_init__(self):
        # The production pool and parser share dependency validation.
        self.make_pool({name: name for name in self.external})

    def make_pool(self, handles, event=None):
        if set(handles) != set(self.external):
            raise ValueError("Expected a handle for each declared external resource")
        return ReadyPool(self.tasks, handles, event)

    def inspect(self, *, simulate=False):
        writers = {name: t.id for t in self.tasks for name in t.outputs}
        parents = {
            t.id: {writers[v] for v in t.inputs.values() if v in writers} for t in self.tasks
        }
        sorter = TopologicalSorter(parents)
        sorter.prepare()
        waves = []
        while sorter.is_active():
            ready = sorter.get_ready()
            waves.append(len(ready))
            sorter.done(*ready)
        report = dict(
            nodes=len(self.tasks),
            external_resources=len(self.external),
            dependency_bindings=sum(v in writers for t in self.tasks for v in t.inputs.values()),
            initially_ready=waves[0],
            topological_waves=waves,
        )
        if simulate:
            pool = self.make_pool({name: name for name in self.external})
            while (item := pool.claim(timeout=0)) is not None:
                key, handles = item
                task = pool.tasks[key]
                if handles != task.inputs:
                    raise RuntimeError(f"Unexpected input handle for {key}")
                pool.complete(key, {name: name for name in task.outputs})
            report["simulated_completions"] = len(pool.done)
        return report


def _name(element, attr):
    value = element.get(attr, "").strip()
    if not value:
        raise ValueError(f"<{element.tag}> requires a nonempty {attr}")
    return value


def _ports_graph(root):
    resources, nodes, producers, bindings = {}, {}, {}, {}
    operations = {}
    for child in root:
        if child.tag == "resource":
            key = _name(child, "id")
            if key in resources or "." in key:
                raise ValueError(f"Invalid or duplicate external resource {key}")
            resources[key] = _name(child, "type")
        elif child.tag == "node":
            key = _name(child, "id")
            if key in nodes or "." in key:
                raise ValueError(f"Invalid or duplicate node {key}")
            inputs, outputs = {}, []
            nodes[key] = inputs, outputs
            operations[key] = child.get("op")
            for port in child:
                name = _name(port, "name")
                if "." in name or name in inputs or f"{key}.{name}" in outputs:
                    raise ValueError(f"Invalid or duplicate port {key}.{name}")
                kind = _name(port, "type")
                if port.tag == "input":
                    inputs[name] = kind
                elif port.tag == "output":
                    full = f"{key}.{name}"
                    producers[full] = kind
                    outputs.append(full)
                else:
                    raise ValueError(f"Unknown node element {port.tag}")
        elif child.tag != "edge":
            raise ValueError(f"Unknown graph element {child.tag}")
    if not nodes:
        raise ValueError("Expected at least one node")
    producers.update(resources)
    for edge in root.findall("edge"):
        src, dst = _name(edge, "from"), _name(edge, "to")
        key, _, port = dst.partition(".")
        if src not in producers or key not in nodes or port not in nodes[key][0]:
            raise ValueError(f"Unknown endpoint {src} -> {dst}")
        if producers[src] != nodes[key][0][port] or dst in bindings:
            raise ValueError(f"Incompatible or duplicate binding {src} -> {dst}")
        bindings[dst] = src
    tasks = []
    for key, (inputs, outputs) in nodes.items():
        resolved = {}
        for name in inputs:
            full = f"{key}.{name}"
            if full not in bindings:
                raise ValueError(f"Unbound input {full}")
            resolved[name] = bindings[full]
        tasks.append(Task(key, resolved, tuple(outputs), operations[key]))
    return ResourceGraph(tuple(tasks), tuple(resources))


def parse_graph(xml):
    """Parse typed nodes or a request manifest. Return the same CPU resource graph."""
    path = Path(xml).resolve()
    root = ET.parse(path).getroot()
    if root.tag != "graph" or root.get("version") != "1":
        raise ValueError("Expected <graph version='1'>")
    if root.find("inputs") is None:
        return _ports_graph(root)
    plan = GraphPlan.from_element(root, path)
    return ResourceGraph(tuple(plan.tasks()), tuple("condition/" + cid for cid in plan.conditions))
