"""CPU regressions for the physical-batch schedule."""

import unittest
from types import SimpleNamespace

from .schedule import denoise, physical_batches


class PipelineTests(unittest.TestCase):
    def test_head_of_line_batching(self):
        rows = [dict(id=i, frames=n, steps=s, height=384, width=672)
                for i, (n, s) in enumerate([(124, 2)] * 3 + [(243, 2), (124, 2), (124, 1)])]
        batches = list(physical_batches(rows, 2))
        self.assertEqual([[r["id"] for r in b] for b in batches], [[0, 1], [2], [3], [4], [5]])
        self.assertEqual(list(physical_batches(rows, 1)), [[r] for r in rows])

    def test_single_stage_call_for_whole_batch_and_feedback(self):
        states = [SimpleNamespace(step_index=0, timesteps=range(2), latent=i) for i in (1, 9)]
        events = []
        def forward(rank, batch, packet):
            events.append((batch[0].step_index, rank))
            rows = [r.latent for r in batch] if rank == 0 else packet
            return [2 * x for x in rows]

        def update(batch, result):
            events.append((batch[0].step_index, "tail"))
            for state, value in zip(batch, result, strict=True):
                state.latent = value + 1
                state.step_index += 1

        self.assertEqual(denoise(states, 3, forward, update), 4)
        self.assertEqual(events, [(step, rank) for step in (0, 1) for rank in (0, 1, 2, "tail")])
        self.assertEqual([s.latent for s in states], [73, 585])
