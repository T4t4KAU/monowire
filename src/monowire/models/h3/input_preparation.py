"""Nonblocking preparation of request-local timestep inputs.

The compute actor launches the time embedder. RequestDataManager owns all
copies, staging and completion waits; only a completed CPU copy is hashed.
No model or shared AdaLN cache is touched by the migration worker.
"""

from ...channels import ready_event
from ...residency import DataHandle


class InputPreparation:
    def __init__(self, manager, key, step, plan, embedding_bytes):
        self.manager = manager
        self.plan = plan  # CPU-only until registration succeeds.
        self.plan_handle = DataHandle(key, f"input_plan:{step}")
        self.embedding_handle = DataHandle(key, f"input_embedding:{step}")
        self.embedding_bytes = embedding_bytes
        self.registered = self.submitted = self.has_key = False
        self.content_key = None

    @property
    def requirements(self):
        return {self.plan_handle: 0, self.embedding_handle: 0}

    def ready(self, embedder, digest=None):
        manager = self.manager
        if not self.registered:
            try:
                manager.register(self.plan_handle, self.plan, location="host")
            except BufferError:
                return False
            self.plan = None
            self.registered = True
        if not self.submitted:
            acquired = manager.acquire_many({self.plan_handle: 0}, output_bytes=self.embedding_bytes)
            if acquired is None:
                return False
            leases, reservation = acquired
            embedding = None
            try:
                embedding = embedder(leases[0].value["unique_timesteps"])
                manager.register_many({self.embedding_handle: embedding},
                                      ready=ready_event(manager.device), reservation=reservation)
                self.submitted = True
            finally:
                manager.release_on_current_stream(leases[0])
                manager.discard_output(reservation, value=embedding, ready=ready_event(manager.device))
        if not self.has_key:
            if digest is not None:
                # acquire queries completion; the worker performs the D2H wait.
                lease = manager.acquire(self.embedding_handle, version=0, location="host")
                if lease is None:
                    return False
                try:
                    self.content_key = digest(lease.value)
                finally:
                    manager.release(lease)
            self.has_key = True
        return True

    def retire(self):
        for handle in self.requirements:
            self.manager.retire(handle)
