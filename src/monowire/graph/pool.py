"""Thread-safe CPU ready queue and immutable resource publication."""

import threading
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter


@dataclass(frozen=True)
class Task:
    id: str
    inputs: dict[str, str]
    outputs: tuple[str, ...]
    operation: str | None = None


class ReadyPool:
    """Publish immutable resource handles and claim each newly runnable task once."""

    def __init__(self, tasks, resources=None, event=None):
        tasks = list(tasks)
        self.tasks = {task.id: task for task in tasks}
        if len(tasks) != len(self.tasks):
            raise ValueError("Duplicate task ID")
        self.resources = dict(resources or {})
        self.event = event or (lambda name, **fields: None)
        self.waiters = defaultdict(list)
        self.missing = {}
        self.queue = OrderedDict()
        self.running = set()
        self.done = set()
        self.error = None
        self.changed = threading.Condition()
        writers = {}
        for task in tasks:
            for port in task.outputs:
                if port in writers or port in self.resources:
                    raise ValueError(f"Duplicate producer for resource {port}")
                writers[port] = task.id
        parents = {}
        for task in tasks:
            needs = {v for v in task.inputs.values() if v not in self.resources}
            unknown = {v for v in needs if v not in writers}
            if unknown:
                raise ValueError(f"{task.id} has unknown inputs {sorted(unknown)}")
            parents[task.id] = {writers[name] for name in needs}
            self.missing[task.id] = len(needs)
            for name in needs:
                self.waiters[name].append(task.id)
        TopologicalSorter(parents).prepare()
        for task in tasks:
            if not self.missing[task.id]:
                self._enqueue(task.id)

    def _enqueue(self, task_id):
        self.queue[task_id] = None
        self.event("enqueue", task_id=task_id, ready=len(self.queue))

    def claim(self, timeout=None, *, operations=None):
        """Claim the earliest compatible task. None means the entire pool has drained.

        Workers specifying operations receive a Task with resolved input handles.
        An unfiltered caller retains the original (id, inputs) return format.
        """
        allowed = (
            None
            if operations is None
            else frozenset((operations,) if isinstance(operations, str) else operations)
        )
        if allowed == frozenset():
            raise ValueError("Expected at least one supported operation")

        def first_ready():
            if allowed is None:
                return next(iter(self.queue), None)
            return next((key for key in self.queue if self.tasks[key].operation in allowed), None)

        with self.changed:
            key = None

            def available():
                nonlocal key
                key = first_ready()
                return key is not None or self.error or len(self.done) == len(self.tasks)

            if not self.changed.wait_for(available, timeout):
                raise TimeoutError("Waiting for compatible graph tasks")
            if self.error:
                raise RuntimeError(self.error)
            if key is None:
                return None
            del self.queue[key]
            self.running.add(key)
            task = self.tasks[key]
            self.event("claim", task_id=key, ready=len(self.queue))
            handles = {port: self.resources[name] for port, name in task.inputs.items()}
            if allowed is None:
                return key, handles
            return Task(key, handles, task.outputs, task.operation)

    def complete(self, task_id, outputs):
        with self.changed:
            if self.error:
                raise RuntimeError(self.error)
            if task_id in self.done:
                if set(outputs) != set(self.tasks[task_id].outputs) or any(
                    self.resources[name] != handle for name, handle in outputs.items()
                ):
                    raise ValueError(f"Conflicting completion for {task_id}")
                return
            if task_id not in self.running or set(outputs) != set(self.tasks[task_id].outputs):
                raise ValueError(f"Invalid completion for {task_id}")
            self.running.remove(task_id)
            self.done.add(task_id)
            self.resources.update(outputs)
            for name in outputs:
                self.event("resource_ready", task_id=task_id, resource=name)
                for key in self.waiters.pop(name, ()):
                    self.missing[key] -= 1
                    if not self.missing[key]:
                        self._enqueue(key)
            self.changed.notify_all()

    def abort(self, reason):
        with self.changed:
            blocked = [key for key in self.tasks if self.missing[key]]
            self.error = self.error or f"{reason}; blocked tasks: {', '.join(blocked)}"
            self.changed.notify_all()
