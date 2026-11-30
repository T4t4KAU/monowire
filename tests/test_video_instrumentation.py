"""CPU contract tests for scoped commit probes; no GPU/model dependencies."""

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch  # Initialize before patch.dict restores sys.modules.

from benchmark.video_production.instrumentation import instrument


def fixture():
    modules = {}

    def module(name, **attributes):
        item = ModuleType(name)
        item.__dict__.update(attributes)
        modules[name] = item
        return item

    def passthrough(*args, **kwargs):
        return args, kwargs

    def owner(name, methods):
        return type(name, (), dict.fromkeys(methods.split(), passthrough))

    base = "vllm_omni.diffusion.models.minimax_h3"
    pipeline = owner("Pipeline", "prepare_encode step_scheduler _encode_text_hidden denoise_step")
    module(base + ".pipeline_minimax_h3", MiniMaxH3Pipeline=pipeline)
    module(
        base + ".vae",
        MiniMaxH3AudioVAE=owner("AudioVAE", "decode_latent"),
        MiniMaxH3VideoVAE=owner("VideoVAE", "encode_image decode_latent"),
    )
    solver = module(
        base + ".scheduling_minimax_h3_euler_ancestral",
        _require_finite_tensor=passthrough,
        _validate_unit_timestep=passthrough,
    )
    module(base, scheduling_minimax_h3_euler_ancestral=solver)
    transformer = owner("Transformer", "finish_transformer_forward prepare_transformer_forward _embed")
    module(base + ".minimax_h3_transformer", MiniMaxH3DiTModel=transformer)
    adapter = owner("Adapter", "prepare_batch _commit _ready_time_inputs")
    module(base + ".denoise_loop", MiniMaxH3DenoiseBranch=owner("Branch", "forward_kwargs"))
    module("monowire.models.h3.input_preparation", InputPreparation=owner("Inputs", "ready"))
    module("monowire.models.h3.tail", update_latents=passthrough, check_status=passthrough)
    module("monowire.residency", RequestDataManager=owner("Manager", "_copy _upload_initial register_initial_async"))
    module(
        "monowire.models.h3.adapter",
        H3RequestAdapter=adapter,
        H3StageAdapter=owner("Stage", "compute"),
    )
    module("monowire.models.h3.encoder_pp", QwenPPTextModel=owner("Encoder", "forward"))
    module(
        "monowire.channels",
        BufferedSender=owner("Sender", "submit"),
        InFlightQueue=owner("InFlight", "reserve"),
        TensorChannel=owner("Channel", "send recv"),
    )
    module("monowire.transport", _StageService=owner("Service", "_next_batch _execute_batch"))
    return modules, adapter, transformer, solver


class CommitInstrumentation(unittest.TestCase):
    def test_only_stage_execution_counts_toward_dit_capture_window(self):
        modules, adapter, _, _ = fixture()
        spans = []

        @contextmanager
        def span(label, **metadata):
            spans.append((label, metadata["category"]))
            yield

        observer = SimpleNamespace(diagnostic=False, nvtx=False, span=span)
        stage = modules["monowire.models.h3.adapter"].H3StageAdapter
        with patch.dict(sys.modules, modules), patch("torch.cuda.is_available", return_value=False):
            with instrument(observer, monowire=True):
                adapter().prepare_batch([SimpleNamespace(request_id="r", step=0)])
                stage().compute(None)
        self.assertEqual(spans, [("Adapter/prepare_batch", "prepare"), ("Stage/compute", "dit")])

    def test_ingress_export_and_suffix_count_one_call_per_batch(self):
        from monowire.models.h3.adapter import H3StageAdapter
        modules, _, _, _ = fixture()
        modules["monowire.models.h3.adapter"].H3StageAdapter = H3StageAdapter
        spans = []
        @contextmanager
        def span(label, **kwargs):
            spans.append((label, kwargs["category"]))
            yield
        transformer = SimpleNamespace(start_layer=0, end_layer=6, adaln_cache=None,
                                      blocks=[lambda x, **kw: x + 1] * 6,
                                      pp_group=SimpleNamespace(rank_in_group=0))
        stage = H3StageAdapter(transformer)
        observer = SimpleNamespace(diagnostic=False, nvtx=False, span=span)
        args = dict(num_requests=1, rope_table=torch.ones(1))
        with patch.dict(sys.modules, modules), patch("torch.cuda.is_available", return_value=False):
            with instrument(observer, monowire=True):
                for _ in range(96):
                    item = SimpleNamespace(payload=dict(next_layer=0, hidden=torch.zeros(1, 1),
                                                        arguments=args, adaln_key=None, entry=None))
                    result = stage.export_requests([item])
                    self.assertEqual(result[0]["hidden"].item(), 6)
                self.assertEqual(spans, [("H3StageAdapter/compute", "dit")] * 96)
                for _ in range(96):
                    stage.compute(dict(hidden=torch.zeros(1, 1), adaln_key=None, **args))
                self.assertEqual(spans, [("H3StageAdapter/compute", "dit")] * 192)

    def test_capture_gating_preserves_arguments_returns_and_restores_methods(self):
        for diagnostic, nvtx, active in (
            (False, False, False),
            (False, True, True),
            (True, False, True),
            (True, True, False),
            (True, True, True),
        ):
            with self.subTest(diagnostic=diagnostic, nvtx=nvtx, active=active):
                modules, adapter, transformer, solver = fixture()
                targets = [
                    (adapter, "_commit", "commit/request_update", (adapter(),)),
                    (
                        transformer,
                        "finish_transformer_forward",
                        "commit/output_projection",
                        (transformer(),),
                    ),
                    (solver, "_require_finite_tensor", "commit/finite_check", ()),
                    (solver, "_validate_unit_timestep", "commit/timestep_check", ()),
                ]
                originals = [getattr(owner, method) for owner, method, _, _ in targets]
                spans = []

                @contextmanager
                def span(label, **metadata):
                    spans.append((label, metadata))
                    yield

                observer = SimpleNamespace(
                    diagnostic=diagnostic, nvtx=nvtx, capture_active=active, span=span,
                    memory=lambda *a, **k: None, interval=10,
                )
                token = object()
                with patch.dict(sys.modules, modules):
                    with instrument(observer, monowire=True):
                        for owner, method, _, args in targets:
                            result = getattr(owner, method)(*args, token, flag=token)
                            self.assertEqual(result[0], (*args, token))
                            self.assertIs(result[1]["flag"], token)
                    for (owner, method, _, _), original in zip(targets, originals):
                        self.assertIs(getattr(owner, method), original)
                expected = (
                    [
                        (label, {"category": "commit_probe", "gpu": False})
                        for _, _, label, _ in targets
                    ]
                    if diagnostic and nvtx and active
                    else []
                )
                self.assertEqual(spans, expected)

    def test_nested_probe_exception_unwinds_and_restores_all_patches(self):
        modules, adapter, _, solver = fixture()
        failure = ValueError("invalid tensor")

        def reject(*args, **kwargs):
            raise failure

        def commit(self, token):
            return solver._require_finite_tensor(token)

        solver._require_finite_tensor = reject
        adapter._commit = commit
        events = []

        @contextmanager
        def span(label, **metadata):
            events.append(("enter", label))
            try:
                yield
            finally:
                events.append(("exit", label))

        observer = SimpleNamespace(diagnostic=True, nvtx=True, capture_active=True, span=span,
                                   memory=lambda *a, **k: None, interval=10)
        with patch.dict(sys.modules, modules):
            with self.assertRaises(ValueError) as caught:
                with instrument(observer, monowire=True):
                    adapter()._commit(object())
            self.assertIs(caught.exception, failure)
            self.assertIs(adapter._commit, commit)
            self.assertIs(solver._require_finite_tensor, reject)
        self.assertEqual(
            events,
            [
                ("enter", "commit/request_update"),
                ("enter", "commit/finite_check"),
                ("exit", "commit/finite_check"),
                ("exit", "commit/request_update"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
