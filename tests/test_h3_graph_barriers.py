"""Exercise graph admission and the pre-decode barrier on two real CPU ranks."""

import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from monowire.graph import GraphPlan
from monowire.models.h3 import graph_execution, graph_worker
from monowire.models.h3.graph_worker import Published
from monowire.models.h3.phased import PhasedH3Engine


def record():
    return {
        "payload": {
            "trajectory": {
                "latents": {
                    "video": [torch.zeros(1, 24, 37, 2, 2)],
                    "audio": [torch.zeros(2, 32, 207)],
                }
            }
        },
        "metadata": {
            "minimax_h3_decode": {
                "height": 32,
                "width": 32,
                "preencode_mp4": True,
                "video_codec_options": None,
                "preencode_batch_frames": 17,
            }
        },
    }


def run_job(rank, base):
    base = Path(base)
    dist.init_process_group(
        "gloo",
        init_method=(base / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=8),
    )
    try:
        engine = object.__new__(PhasedH3Engine)
        engine.rank, engine.pp_size, engine.cpu_group = rank, 2, dist.group.WORLD
        engine.phase_parallel = NS(decoder=NS(ranks=(0, 1)))
        engine._phase = lambda name, operation: operation()

        def encode(*args, on_condition, **kw):
            if rank == 0:
                on_condition("c", 1, {})

        for case in ("pool_log", "worker_log", "truncated", "success"):
            root = base / case
            if rank == 0:
                (root / "_graph").mkdir(parents=True)
                if case == "pool_log":
                    (root / "_graph/pool-0.jsonl").mkdir()
                elif case == "worker_log":
                    (root / "dit-rank-1.jsonl").mkdir()
                else:
                    (root / "_graph/pool-1.jsonl").mkdir()  # unused on peer
            dist.barrier()
            plan = GraphPlan(
                {"c": {}},
                {key: {"condition_id": "c", "seed": 1} for key in ("a", "b")},
                {},
                {},
                root,
                {},
            )

            def denoise(*args, graph_worker):
                client = graph_worker.client
                if rank == 0:
                    tasks = [client(None), client(None)]
                dist.barrier()
                if rank == 1:
                    assert client(None) == (-1, None)
                dist.barrier()
                if rank == 0:
                    for key, spec in tasks:
                        path = Path(spec["destination"])
                        path.parent.mkdir(exist_ok=True)
                        torch.save(record(), path)
                        client(Published(key, str(path)))
                    if case == "truncated":
                        path.write_bytes(b"")

            engine._denoise = denoise

            def load_decoder():
                (root / f"decoder-{rank}").touch()
                return object()

            def decode(items, sampling, *, decoder):
                items[0].output.output = (b"test output", None)

            engine._load_decoder, engine._decode = load_decoder, decode
            params = {"frames": 124, "height": 32, "width": 32}
            with (
                patch.object(graph_execution, "encode_conditions", encode),
                patch.object(graph_execution, "condition_params", return_value=params),
                patch.object(graph_worker, "sampling_params", return_value=None),
                patch.dict(os.environ, MONOWIRE_REPLICA_IO_TIMEOUT="0.2"),
            ):
                try:
                    result = graph_execution._run_phases(
                        engine, plan if rank == 0 else None, root, False
                    )
                except RuntimeError as exc:
                    expected = {
                        "pool_log": "pool-0.jsonl",
                        "worker_log": "dit-rank-1.jsonl",
                        "truncated": "Invalid final latent for b",
                    }
                    assert case in expected and expected[case] in str(exc), str(exc)
                    assert not list(root.glob("decoder-*"))
                    assert not (root / "videos").exists()
                else:
                    assert case == "success"
                    assert (root / f"decoder-{rank}").is_file()
                    if rank == 0:
                        assert result.is_file()
                        assert all((root / f"videos/{key}.mp4").is_file() for key in ("a", "b"))
            dist.barrier()
    finally:
        dist.destroy_process_group()


class GraphBarrierTests(unittest.TestCase):
    def test_distributed_logs_short_claim_and_decode_barrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(run_job, args=(tmp,), nprocs=2)

    def test_latent_structure_and_storage_integrity(self):
        spec = {"height": 32, "width": 32}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latent.pt"
            for case in ("missing_audio", "invalid_tensor", "missing_options", "crc"):
                with self.subTest(case=case):
                    value = record()
                    av = value["payload"]["trajectory"]["latents"]
                    if case == "missing_audio":
                        del av["audio"]
                    elif case == "invalid_tensor":
                        av["video"] = [torch.zeros(2)]
                    elif case == "missing_options":
                        del value["metadata"]["minimax_h3_decode"]["video_codec_options"]
                    torch.save(value, path)
                    if case == "crc":
                        with ZipFile(path) as archive:
                            info = next(
                                i for i in archive.infolist() if i.filename.endswith("/data/0")
                            )
                        with path.open("r+b") as stream:
                            stream.seek(info.header_offset + 26)
                            name_size = int.from_bytes(stream.read(2), "little")
                            extra_size = int.from_bytes(stream.read(2), "little")
                            stream.seek(name_size + extra_size, 1)
                            stream.write(b"\xff")
                    with self.assertRaises((ValueError, KeyError)):
                        graph_worker.validate_final_latent(path, spec)
