"""Ready-pool endpoint for the replica claim/publish transport."""


class PoolBroker:
    """Translate the existing per-replica claim/publish protocol into handle delivery."""

    def __init__(self, setup):
        self.pool, self.specs = setup
        self.owners = {}

    def claim_with_timeout(self, owner, timeout):
        try:
            task = self.pool.claim(timeout=timeout, operations="denoise")
        except TimeoutError:
            return -1, None  # the worker can poll again while other tasks run
        if task is None:
            return None
        key, handles = task.id, task.inputs
        self.owners[key] = owner
        spec = dict(self.specs[key], condition=handles["condition"])
        if spec["window"] is not None:
            spec["window"] = {
                **spec["window"],
                **{k: v for k, v in handles.items() if k != "condition"},
            }
        return key, spec

    def dispatch(self, owner, op, value=None):
        if op == "abort":
            self.abort(value)
            return
        if op == "claim":
            return self.claim_with_timeout(owner, 1.0)
        if op == "ack" and (value == -1 or self.owners.get(value) == owner):
            return
        if op == "publish" and self.owners.get(value.request_id) == owner:
            if value.handle != self.specs[value.request_id]["destination"]:
                raise ValueError(f"Unexpected artifact handle for {value.request_id}")
            self.pool.complete(value.request_id, {"latent/" + value.request_id: value.handle})
            return
        raise ValueError(f"Invalid {op} from rank {owner}")

    def abort(self, reason):
        self.pool.abort(reason)

    def close(self):
        self.owners.clear()
