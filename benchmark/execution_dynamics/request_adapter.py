"""Synthetic recurrent requests: materialize only when prefix capacity is available."""

import torch

from monowire.continuous import PreparedStep


class RequestAdapter:
    def __init__(self, templates, model, policy=None):
        self.templates = templates
        self.model = model
        self.policy = policy

    def accepts_batch(self, items, item):
        return self.policy is None or self.policy.accepts(items, item)

    async def admit(self, key, value):
        item, steps = value
        return dict(
            key=key, step=0, steps=steps, hidden=None, length=item["length"], index=item["index"]
        )

    def prepare(self, state):
        # Metadata remains compatible with the workload-based batch selector.
        return PreparedStep(
            state["key"],
            state["step"],
            False,
            "dense-h3",
            dict(state=state, arguments=self.templates[state["length"]]["arguments"]),
        )

    def prepare_batch(self, prepared):
        for item in prepared:
            state = item.payload.pop("state")
            hidden = state.pop("hidden", None)
            if hidden is None:
                if state["step"] != 0:
                    raise RuntimeError("Missing feedback hidden for a recurrent step")
                hidden = self.templates[state["length"]]["hidden"].clone()
                hidden.add_(state["index"] * 0.001)
            # Transfer ownership, rather than retaining a second state reference.
            # H3StageAdapter.export_requests removes this hidden after local work;
            # transport owns its exported tensors through send completion.
            item.payload.update(
                hidden=hidden, adaln_key=None, transformer=self.model, next_layer=0, entry=None
            )
        return prepared

    def commit(self, state, prepared, output):
        assert state["step"] == prepared.step
        state["hidden"] = output
        state["step"] += 1

    def finished(self, state):
        return state["step"] == state["steps"]

    async def finish(self, state):
        f = state["hidden"].float()
        summary = torch.stack(
            [
                f.sum(),
                f.abs().sum(),
                f.square().sum(),
                f.abs().max(),
                torch.isfinite(f).all().float(),
            ]
        )
        return dict(length=state["length"], steps=state["step"], summary=summary)

    def release(self, state):
        state.clear()

    async def close(self):
        pass
