"""Static physical batches, each owning the pipeline until its last timestep."""

from contextlib import nullcontext
from itertools import groupby, islice


def physical_batches(rows, limit):
    """Coalesce consecutive compatible FL2VA inputs, preserving arrival order."""
    if limit < 1:
        raise ValueError("The physical batch size must be positive")
    def key(row):
        return row["frames"], row["height"], row["width"], row["steps"]

    for _, group in groupby(rows, key):
        while batch := list(islice(group, limit)):
            yield batch


def denoise(states, stages, forward, update, *, step_range=None):
    steps = len(states[0].timesteps)
    if any(s.step_index != 0 or len(s.timesteps) != steps for s in states):
        raise ValueError("A physical batch must start together and share its step count")
    for step in range(steps):
        with step_range(step) if step_range else nullcontext():
            packet = None
            for rank in range(stages):
                packet = forward(rank, states, packet)
            update(states, packet)
    return steps * len(states)
