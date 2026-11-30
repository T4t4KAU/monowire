"""Real Gloo state/hidden/feedback channels, including a two-stage topology."""

import asyncio
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from monowire.channels import close_channels, create_channels
from monowire.continuous import ContinuousConfig, PreparedStep
from monowire.device_memory import DeviceMemoryLimits, DeviceMemoryPool
from monowire.models.h3.tail import TailIngress, TailUpdates, create_state_channels
from monowire.topology import PipelineTopology
from monowire.transport import PipelineExecutor, serve_stage


class ToyStage:
    def __init__(self, rank):
        self.group = self.pp_group = SimpleNamespace(rank_in_group=rank, device="cpu")
        self.adaln_cache = None

    def validate(self, prepared):
        pass

    def export_requests(self, prepared):
        return [dict(p.payload) for p in prepared]

    def combine_requests(self, items):
        packet = {"hidden": torch.cat([item["hidden"] for item in items])}
        if "t_emb" in items[0]:
            packet["t_emb"] = items[0]["t_emb"]
        return packet

    def compute(self, packet):
        packet["hidden"] = packet["hidden"] + 1
        return packet

    def finish_transformer_forward(self, hidden, **context):
        if "embedding_value" in context:
            torch.testing.assert_close(context["infer_out_pos"], torch.arange(3))
            torch.testing.assert_close(context["audio_pos"], torch.arange(3, 6))
            torch.testing.assert_close(context["t_emb"], torch.tensor([context["embedding_value"]]))
            torch.testing.assert_close(context["update_mask"], torch.ones(3, dtype=torch.bool))
            torch.testing.assert_close(context["update_audio_mask"], torch.zeros(3, dtype=torch.bool))
        return hidden[:3], hidden[3:]


def run_tail_worker(rank, path, world, small=False, strategy=None, contexts=False, host_bytes=None, compact=False):
    dist.init_process_group(
        "gloo",
        init_method=Path(path).as_uri(),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=20),
    )
    topology = PipelineTopology((1,) * world, buffer_size=2)
    config = ContinuousConfig(
        4,
        1,
        1,
        update_location="tail",
        state_gpu_bytes=1000 if contexts else 196 if small else 64 * 1024,
        state_cpu_bytes=host_bytes or 64 * 1024,
        state_pinned_bytes=32 * 1024,
    )
    pool = None
    if strategy is not None:
        default_arena = strategy.endswith("_default")
        strategy = strategy.removesuffix("_default")
        limits = DeviceMemoryLimits(workspace_bytes=1024, headroom_bytes=1024,
                                    progress_bytes=8192, dictionary_bytes=128,
                                    buffer_bytes=None if default_arena else 4096,
                                    buffer_strategy=strategy)
        pool = DeviceMemoryPool("cpu", limits, available=lambda: 128 * 1024)
    channels = create_channels(topology, "cpu", memory_pool=pool)
    side = create_state_channels(topology, "cpu", config, pool=pool)
    stage = ToyStage(rank)
    if rank == 0:
        stage.state_link = TailIngress(side[0, world - 1], config, "cpu")
    elif rank == world - 1:
        stage.tail_updates = TailUpdates(stage, side[0, world - 1], config, pool=pool)

    async def run():
        executor = PipelineExecutor(stage, topology, channels)
        executor.start()

        def prepared(key, step, bad=False):
            message = dict(
                key=key,
                step=step,
                final=step == 2,
                context={"t_emb": torch.zeros(150 if contexts else 1)},
                adaln_key=None,
                schedule={name: (0.0, 1.0, 0.5) for name in ("video", "audio")},
            )
            if step == 0:
                message["initial"] = {name: torch.ones(3, 2) for name in ("video", "audio")}
                message["static"] = {
                    name: dict(
                        indices=torch.arange(3),
                        anchor_indices=torch.empty(0, dtype=torch.long),
                        row_map=torch.arange(3),
                        anchor=None,
                        locked=None,
                    )
                    for name in ("video", "audio")
                }
            block_metadata = {}
            if compact:
                embedding_value = float(ord(key[-1]) + step)
                message["context"] = {"embedding_value": embedding_value}
                message["context_refs"] = ("t_emb", "update_mask", "update_audio_mask", "infer_out_pos", "audio_pos")
                block_metadata["t_emb"] = torch.tensor([embedding_value])
                if step == 0:
                    message["static"]["positions"] = dict(infer_out_pos=torch.arange(3), audio_pos=torch.arange(3, 6))
                    message["static"]["video"]["mask"] = torch.ones(3, dtype=torch.bool)
                    message["static"]["audio"]["mask"] = torch.zeros(3, dtype=torch.bool)
            return PreparedStep(
                key,
                step,
                False,
                "toy",
                dict(
                    hidden=torch.full((6, 2), float("nan") if bad else 0.0),
                    compatibility="toy",
                    tail_state=message,
                    state_route=(key, step),
                    data_leases=[],
                    **block_metadata,
                ),
            )

        async def submit(p):
            while not executor.can_submit or not executor.can_submit_prepared([p]):
                await asyncio.sleep(0.001)
            result = await asyncio.wait_for(executor.submit([p])[0], 15)
            assert "local_ready" in result and result["local_ready"] is None  # CPU channel drained.
            return result

        history = []

        async def complete_request(i):
            for step in range(3):
                result = await submit(prepared(f"r{i}", step))
                history.append(result)
                assert result["key"] == f"r{i}"
                assert result["step"] == step and result["version"] == step + 1
                torch.testing.assert_close(
                    result["video"], torch.full((3, 2), 1 + (step + 1) * 0.5 * (world - 1))
                )
                torch.testing.assert_close(result["audio"], result["video"])
            stage.state_link.retire(f"r{i}")

        if host_bytes is not None:
            # A count limit of four is still capped by backing capacity. Run
            # admitted requests through all steps while newcomers await credit;
            # no blocked initial packet may precede an active request's next step.
            await asyncio.wait_for(asyncio.gather(*(complete_request(i) for i in range(3))), 15)
            assert not stage.state_link.manager.backing
        else:
            for step in range(3):
                results = await asyncio.gather(*(submit(prepared(f"r{i}", step)) for i in range(3)))
                for i, result in enumerate(results):
                    history.append(result)
                    assert result["key"] == f"r{i}"
                    assert result["step"] == step and result["version"] == step + 1
                    torch.testing.assert_close(
                        result["video"], torch.full((3, 2), 1 + (step + 1) * 0.5 * (world - 1)))
                    torch.testing.assert_close(result["audio"], result["video"])
        try:
            await submit(prepared("bad", 0, bad=True))
        except RuntimeError as error:
            assert "Non-finite" in str(error)
        else:
            raise AssertionError("Invalid update was published")
        stage.state_link.retire("bad")
        # Cancellation before all iterations must release remote retained state.
        await submit(prepared("cancel", 0))
        stage.state_link.retire("cancel")
        await executor.close()
        for result in history:
            torch.testing.assert_close(result["video"],
                                       torch.full((3, 2), 1 + result["version"] * 0.5 * (world - 1)))
        stage.state_link.close()

    try:
        with torch.inference_mode():
            if rank == 0:
                asyncio.run(run())
            else:
                serve_stage(stage, topology, channels, batch_size=1)
                if rank == world - 1:
                    assert stage.tail_updates.manager.snapshot()["used"] == {"device": 0, "host": 0}
        dist.barrier()
    finally:
        close_channels(side)
        close_channels(channels)
        if pool is not None:
            pool.drain()
        dist.destroy_process_group()


class StateSubmissionTests(unittest.IsolatedAsyncioTestCase):
    async def check_state_order(self, device):
        from monowire.models.h3.adapter import H3StageAdapter

        order = []
        cuda = torch.device(device).type == "cuda"
        channel_stream = torch.cuda.Stream() if cuda else None
        state_copy = []
        copied = torch.cuda.Event(enable_timing=True) if cuda else None
        def send_state(message, ready, on_sent):
            order.append("state")
            if cuda:
                with torch.cuda.stream(channel_stream):
                    channel_stream.wait_event(ready)
                    state_copy.append(message["data"].clone())
                    copied.record()
                    on_sent(copied)
            else:
                on_sent(None)

        def block(hidden, **kwargs):
            if cuda and order[-1] == "state":
                torch.cuda._sleep(400000000)
            order.append("block")
            return hidden + 1

        group = SimpleNamespace(rank_in_group=0, device=device)
        stage = H3StageAdapter(SimpleNamespace(start_layer=0, end_layer=6, blocks=[block] * 6,
                                                pp_group=group, adaln_cache=None))
        queue = SimpleNamespace(full=lambda: False)
        link = object.__new__(TailIngress)
        link.device = device
        link.sender = SimpleNamespace(check=lambda: None, queue=queue, submit_nowait=send_state)
        stage.state_link = link
        executor = PipelineExecutor(stage, PipelineTopology((6, 6)), {})
        executor.start = lambda: None
        executor.sender = SimpleNamespace(queue=queue, submit_nowait=lambda *args: order.append("hidden"))
        data = torch.ones(1, device=device)
        prepared = PreparedStep("r", 0, False, "shape", dict(
            next_layer=0, transformer=stage.transformer, hidden=data[:, None],
            arguments=dict(num_requests=1, rope_table=data), adaln_key=None, entry=None,
            state_route=("r", 0), state=SimpleNamespace(extra={"monowire_data_leases": []}),
            tail_state={"data": data}, state_ready=torch.cuda.current_stream().record_event() if cuda else None,
            data_leases=[]))
        future, = executor.submit([prepared])
        self.assertEqual(order, ["state"] + ["block"] * 6 + ["hidden"])
        if cuda:
            computed = torch.cuda.Event(enable_timing=True)
            computed.record()
            computed.synchronize()
            copied.synchronize()
            # Compare device timestamps. Cold host-side setup can outlast both streams.
            self.assertGreater(copied.elapsed_time(computed), 0)
            torch.testing.assert_close(state_copy[0], data)
        future.cancel()

    async def test_state_sent_before_local_blocks(self):
        await self.check_state_order("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_state_copy_completes_before_queued_local_blocks(self):
        await self.check_state_order("cuda:0")


class TailTransportTests(unittest.TestCase):
    def test_projection_reuses_hidden_and_static_data_including_zero_tensor_state_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(run_tail_worker, args=(str(Path(directory) / "store"), 3, False, None,
                                            False, None, True), nprocs=3, join=True)

    def test_host_pressure_defers_new_requests_without_blocking_active_steps(self):
        for host_bytes in (200, 400):
            with self.subTest(host_bytes=host_bytes), tempfile.TemporaryDirectory() as directory:
                mp.spawn(run_tail_worker,
                         args=(str(Path(directory) / "store"), 3, True, None, False, host_bytes),
                         nprocs=3, join=True)

    def test_independent_state_channel_and_compact_feedback(self):
        for world in (2, 3):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as directory:
                mp.spawn(
                    run_tail_worker,
                    args=(str(Path(directory) / "store"), world),
                    nprocs=world,
                    join=True,
                )

    def test_small_residency_prefetches_under_pressure(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                run_tail_worker, args=(str(Path(directory) / "store"), 3, True), nprocs=3, join=True
            )

    def test_recycled_feedback_cannot_overwrite_published_latents(self):
        for strategy in ("ring", "pool"):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as directory:
                mp.spawn(run_tail_worker,
                         args=(str(Path(directory) / "store"), 3, False, strategy),
                         nprocs=3, join=True)

    def test_default_receive_arenas_leave_tail_working_capacity(self):
        for strategy in ("ring_default", "pool_default"):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as directory:
                mp.spawn(run_tail_worker,
                         args=(str(Path(directory) / "store"), 3, False, strategy),
                         nprocs=3, join=True)

    def test_contexts_larger_than_residency_can_be_swapped(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(run_tail_worker,
                     args=(str(Path(directory) / "store"), 3, False, None, True),
                     nprocs=3, join=True)
