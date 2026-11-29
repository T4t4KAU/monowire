"""H3 packed attention and timestep isolation."""

import unittest

import torch


class PackingTests(unittest.TestCase):
    def test_single_and_packed_batches_reject_unsupported_attention(self):
        from monowire.models.h3.packing import pack_block_kwargs

        for option in ({"vdn_window": 0},):
            for size in (1, 2):
                with self.subTest(option=option, size=size), self.assertRaises(ValueError):
                    pack_block_kwargs([dict(num_requests=1, **option)] * size)

    def test_packed_padding_and_timestep_offsets(self):
        from monowire.models.h3.packing import pack_block_kwargs

        def args(used, total, timesteps):
            return dict(
                num_requests=1,
                packed_total=total,
                max_seqlen=used,
                cu_seqlens=torch.tensor([0, used, total], dtype=torch.int32),
                t_emb=torch.zeros(timesteps, 4),
                combined_indices=torch.zeros(total, dtype=torch.long),
                rope_table=torch.zeros(total, 4),
            )

        packed = pack_block_kwargs([args(5, 5, 2), args(4, 6, 1)])
        self.assertEqual(packed["cu_seqlens"].tolist(), [0, 5, 9, 11])
        self.assertEqual(packed["combined_indices"].tolist(), [0] * 5 + [6] * 6)
        self.assertEqual(packed["t_emb"].shape[0], 3)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda_packing_does_not_wait_for_prior_compute(self):
        from monowire.models.h3.packing import pack_block_kwargs

        def args(used, total):
            return dict(num_requests=1, packed_total=total, max_seqlen=used,
                        cu_seqlens=torch.tensor([0, used, total], device="cuda", dtype=torch.int32),
                        t_emb=torch.zeros(2, 4, device="cuda"),
                        combined_indices=torch.zeros(total, device="cuda", dtype=torch.long),
                        rope_table=torch.zeros(total, 4, device="cuda"))

        packets = [args(5, 5), args(4, 6), args(2, 4)]
        pack_block_kwargs(packets)
        torch.cuda.synchronize()
        torch.cuda._sleep(500_000_000)
        previous = torch.cuda.Event()
        previous.record()
        packed = pack_block_kwargs(packets)
        self.assertFalse(previous.query(), "Packing waited for preceding CUDA work")
        self.assertEqual(packed["cu_seqlens"].tolist(), [0, 5, 9, 11, 13, 15])
