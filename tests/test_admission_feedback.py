"""Exercise the real H3 admission and feedback lifecycle with a tiny codec."""
import asyncio
import gc
import threading
import unittest
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch

from monowire.models.h3.adapter import H3RequestAdapter
from monowire.residency import DataHandle, RequestDataManager


@dataclass
class Sampling:
    lora_request: object = None
    extra_args: object = None


def tiny_admission(device, native):
    manager = RequestDataManager(device, gpu_bytes=32768, cpu_bytes=65536, pinned_bytes=16384)
    transformer = SimpleNamespace(arch=SimpleNamespace(time_embed_dim=8),
                                  request_cache=SimpleNamespace(entries={}))
    conditioning = SimpleNamespace(task="t2va", keyframe_frame_indices=(), guide_blocks=())

    def encode(state, *, prepared_context, before_denoise):
        context = prepared_context or dict(latent_t=1, latent_h=2, latent_w=2, audio_t=1,
                                           text_embeddings=state.prompt["embedding"])
        before_denoise(context)
        mask = torch.ones(1, dtype=torch.bool)
        state.latents = torch.ones(1, 96, device=device)
        state.extra.update({
            native._STEP_TRANSFORMER: transformer,
            native._STEP_AUDIO_ROWS: torch.ones(2, 32, device=device),
            native._STEP_COND_ANCHOR: None, native._STEP_AUDIO_ANCHOR: None,
            native._STEP_BRANCH: SimpleNamespace(update_mask=mask, audio_update_mask=mask.repeat(2),
                                                 update_mask_dev=mask.to(device), audio_update_mask_dev=mask.repeat(2).to(device),
                                                 locked_audio_rows=None, static_kwargs={}),
            native._STEP_VIDEO_SOLVER: SimpleNamespace(), native._STEP_AUDIO_SOLVER: SimpleNamespace(),
        })
        return state

    pipeline = SimpleNamespace(device=device, load_text_encoder=False, load_vae_encoder=False,
                               transformer=transformer, prepare_encode=encode,
                               _resolve_task=lambda task: task,
                               _extract_encoder_conditioning=lambda prompt: conditioning,
                               monowire_state_link=SimpleNamespace(manager=manager, retire=manager.retire_request))
    return H3RequestAdapter(pipeline), ({"embedding": torch.ones(1, 8)}, Sampling())


class AdmissionFeedbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Native import is optional in the CPU suite. Exercise adapter code and
        # actual manager operations in both environments.
        try:
            from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as native
        except ImportError:
            names = ("TRANSFORMER", "AUDIO_ROWS", "COND_ANCHOR", "AUDIO_ANCHOR", "BRANCH",
                     "VIDEO_SOLVER", "AUDIO_SOLVER", "VIDEO_EDIT", "AUDIO_EDIT")
            native = SimpleNamespace(**{"_STEP_" + n: n for n in names})
            def request(**kwargs):
                return SimpleNamespace(extra={}, timesteps=None, step_index=0, **kwargs)
            modules = {
                "vllm_omni.diffusion.models.minimax_h3": SimpleNamespace(pipeline_minimax_h3=native),
                "vllm_omni.diffusion.worker.utils": SimpleNamespace(StepRequestState=request),
            }
            self.enterContext(patch.dict("sys.modules", modules))
        self.native = native

    async def test_retained_upload_error_releases_admitted_latents(self):
        await self.check_retained_upload_error("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_retained_upload_error_releases_cuda_latents(self):
        await self.check_retained_upload_error("cuda:0")

    async def check_retained_upload_error(self, device):
        adapter, inputs = tiny_admission(device, self.native)
        manager = adapter.state_link.manager
        latents = []

        def fail(values, ready):
            for handle, value in values.items():
                if handle.name == "latents":
                    latents.extend(weakref.ref(t) for t in value.values())
            raise OSError("injected initial upload failure")

        manager._upload_initial = fail
        try:
            try:
                await adapter.admit("failed", inputs)
            except OSError as error:
                saved = error  # assertRaises would strip the traceback.
            else:
                self.fail("admission unexpectedly succeeded")
            self.assertEqual(str(saved), "injected initial upload failure")
            self.assertIsNotNone(saved.__traceback__)
            manager.poll()
            gc.collect()
            self.assertEqual(manager.used, {"device": 0, "host": 0})
            self.assertEqual(manager.pinned_used, 0)
            self.assertEqual(len(latents), 2)
            self.assertTrue(all(ref() is None for ref in latents))
        finally:
            await adapter.close()
            manager.close()

    async def test_row_indices_built_off_dispatch_thread(self):
        adapter, inputs = tiny_admission("cpu", self.native)
        threads = []
        original = torch.nonzero
        def record_thread(*args):
            threads.append(threading.get_ident())
            return original(*args)
        try:
            with patch.object(torch, "nonzero", record_thread):
                state = await adapter.admit("thread", inputs)
            adapter.release(state)
            self.assertEqual(len(threads), 4)
            self.assertNotIn(threading.get_ident(), threads)
        finally:
            await adapter.close()
            adapter.state_link.manager.close()

    async def test_admit_commit_and_retire(self):
        for oversized in (True, False):
            adapter, inputs = tiny_admission("cpu", self.native)
            manager = adapter.state_link.manager
            try:
                with patch("monowire.models.h3.io.ready_event", side_effect=AssertionError("caller event")):
                    state = await adapter.admit("probe", inputs)
                key = state.extra["monowire_data_key"]
                handle = DataHandle(key, "latents")
                reservation = manager.reserve_output(manager.size(handle), request_id=key)
                state.extra["monowire_output_reservation"] = reservation
                output = dict(kind="tail_update", key=key, step=0, version=1, local_ready=None,
                              video=torch.ones(1, 97 if oversized else 96), audio=torch.ones(2, 32))
                with patch("monowire.models.h3.adapter.ready_event", side_effect=AssertionError("caller event")):
                    if oversized:
                        with self.assertRaisesRegex(ValueError, "reservation"):
                            adapter.commit(state, None, output)
                        self.assertEqual(state.step_index, 0)
                    else:
                        adapter.commit(state, None, output)
                        lease = manager.acquire(handle, version=1)
                        self.assertIsNotNone(lease)
                        manager.release(lease)
                adapter.release(state)
                self.assertFalse(manager.writes)
                self.assertFalse(manager.backing)
                self.assertEqual(manager.used, {"device": 0, "host": 0})
            finally:
                await adapter.close()
                manager.close()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_feedback_ready_on_receive_stream_ignores_dispatch_backlog(self):
        adapter, inputs = tiny_admission("cuda:0", self.native)
        manager = adapter.state_link.manager
        state = None
        try:
            state = await adapter.admit("feedback", inputs)
            key = state.extra["monowire_data_key"]
            handle = DataHandle(key, "latents")
            state.extra["monowire_output_reservation"] = manager.reserve_output(manager.size(handle), request_id=key)
            stream = torch.cuda.Stream(device=manager.device)
            with torch.cuda.stream(stream):
                output = dict(kind="tail_update", step=0, version=1, key=key,
                              video=torch.ones(1, 96, device=manager.device),
                              audio=torch.ones(2, 32, device=manager.device))
                output["local_ready"] = stream.record_event()
            output["local_ready"].synchronize()
            torch.cuda._sleep(200000000)
            prior = torch.cuda.current_stream().record_event()
            adapter.commit(state, None, output)
            lease = manager.acquire(handle, version=1)
            self.assertIsNotNone(lease)
            manager.release(lease)
            self.assertFalse(prior.query())
        finally:
            if state is not None:
                adapter.release(state)
            await adapter.close()
            manager.close()

    async def test_host_read_waits_for_producer_in_worker(self):
        adapter, inputs = tiny_admission("cpu", self.native)
        entered, resume = threading.Event(), threading.Event()
        layout = inputs[0]["embedding"]

        class Producer:
            def synchronize(self):
                entered.set()
                if not resume.wait(3):
                    raise TimeoutError("producer timed out")
                layout.fill_(7)

        adapter.estimate_request_bytes = lambda value: int(value[0]["embedding"][0, 0])
        try:
            estimate = asyncio.create_task(adapter.estimate_request_bytes_async(inputs, ready=Producer()))
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.assertFalse(estimate.done())
            resume.set()
            self.assertEqual(await estimate, 7)
        finally:
            resume.set()
            await adapter.close()
            adapter.state_link.manager.close()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    async def test_pinned_layout_admission_reads_completed_d2h(self):
        adapter, inputs = tiny_admission("cuda:0", self.native)
        layout = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        inputs[0]["layout"] = layout
        observed = []
        extract = adapter.pipeline._extract_encoder_conditioning
        def read(prompt):
            observed.append(prompt["layout"].tolist())
            return extract(prompt)
        adapter.pipeline._extract_encoder_conditioning = read
        producer = torch.cuda.Stream()
        state = None
        try:
            with torch.cuda.stream(producer):
                source = torch.full((1,), 7, dtype=torch.int32, device="cuda:0")
                torch.cuda._sleep(200000000)
                layout.copy_(source, non_blocking=True)
                deps = adapter.admission_dependencies(inputs)
            self.assertIsNotNone(deps["ready"])
            state = await adapter.admit("pinned", inputs, **deps)
            self.assertEqual(observed, [[7]])
        finally:
            if state is not None:
                adapter.release(state)
            await adapter.close()
            adapter.state_link.manager.close()

    async def test_dependency_captured_only_for_external_device_inputs(self):
        adapter, inputs = tiny_admission("cpu", self.native)
        try:
            adapter.io.device = torch.device("cuda:0")
            with patch("monowire.models.h3.adapter.ready_event", return_value=object()) as event:
                self.assertEqual(adapter.admission_dependencies(inputs), {"ready": None})
                event.assert_not_called()
                inputs[1].extra_args = {"tensor": torch.empty(1, device="meta")}
                self.assertIs(adapter.admission_dependencies(inputs)["ready"], event.return_value)
                event.assert_called_once()
        finally:
            await adapter.close()
            adapter.state_link.manager.close()
