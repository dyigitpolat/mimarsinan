"""
Shared fixtures for mimarsinan test suite.

Provides:
- MockPipeline: lightweight pipeline stand-in for testing steps in isolation.
- Minimal model, config, IR graph, and platform constraint fixtures.
"""

import sys
import os
import tempfile

# The default suite is deterministic CPU: xdist workers interleave unit and
# integration tests, so device state must be uniform session-wide. Opt into
# GPU runs with MIMARSINAN_TEST_CUDA=1.
if os.environ.get("MIMARSINAN_TEST_CUDA") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# A Lava wave starts one runtime (about 40 processes and threads) per wave worker, and the default is one worker per
# CPU: on a 128-CPU host one test reached 517 tasks, past a task cap that other tests share.
os.environ.setdefault("MIMARSINAN_LOIHI_WAVE_WORKERS", "2")

import pytest
import torch
import torch.nn as nn
import numpy as np

# One torch thread per worker: N workers × N OpenMP threads thrashes the host.
torch.set_num_threads(1)

# Every third-party dependency -- lava-nc, spikingjelly, sanafe -- is installed
# from the manifest (pyproject.toml); only mimarsinan's own src/ is injected,
# so the suite runs against a checkout without an editable install.
_repo_root = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_repo_root, "src"))

from mimarsinan.models.perceptron_mixer.perceptron import Perceptron
from mimarsinan.models.perceptron_mixer.perceptron_flow import PerceptronFlow
from mimarsinan.models.nn.layers import (
    TransformedActivation,
    ClampDecorator,
    QuantizeDecorator,
    LeakyGradReLU,
)
from mimarsinan.mapping.mapping_utils import (
    InputMapper,
    PerceptronMapper,
    Ensure2DMapper,
    EinopsRearrangeMapper,
    ModuleMapper,
    ModelRepresentation,
)
from mimarsinan.mapping.ir import IRGraph, IRSource, NeuralCore
from mimarsinan.data_handling.data_provider import DataProvider, ClassificationMode
from mimarsinan.model_training.training_utilities import BasicClassificationLoss
from sanafe_plugins import build_before_the_workers


def pytest_configure(config):
    build_before_the_workers(config)


# ---------------------------------------------------------------------------
# MockPipeline — lightweight stand-in for Pipeline
# ---------------------------------------------------------------------------

class _NoopReporter:
    """Absorbs all report calls silently."""
    def report(self, *args, **kwargs):
        pass
    def console_log(self, *args, **kwargs):
        pass
    def finish(self):
        pass


class MockPipeline:
    """
    Minimal pipeline mock that satisfies PipelineStep's interface.

    Usage in a test::

        mock = MockPipeline(config={...})
        mock.seed("model", some_model)
        step = SomeStep(pipeline=mock)
        step.run()
        result = mock.cache["SomeStep.model"]
    """

    def __init__(self, config=None, working_directory=None, data_provider_factory=None):
        self.cache = {}
        self.key_translations = {}
        self.config = config or default_config()
        self.working_directory = working_directory or tempfile.mkdtemp()
        self.data_provider_factory = data_provider_factory or MockDataProviderFactory()
        self.loss = BasicClassificationLoss()
        self.reporter = _NoopReporter()
        self._target_metric = 0.0

    # -- Pipeline interface used by PipelineStep --

    def get_entry(self, step, key):
        real_key = self._translate_key(step.name, key)
        return self.cache.get(real_key)

    def add_entry(self, step, key, obj, load_store_strategy="basic"):
        real_key = step.name + "." + key
        self.cache[real_key] = obj

    def update_entry(self, step, key, obj, load_store_strategy="basic"):
        old_key = self._translate_key(step.name, key)
        if old_key in self.cache:
            del self.cache[old_key]
        new_key = step.name + "." + key
        self.cache[new_key] = obj

    def get_target_metric(self):
        return self._target_metric

    def set_target_metric(self, v):
        self._target_metric = v

    # -- Helpers for tests --

    def seed(self, virtual_key, obj, *, step_name="Seed"):
        """Pre-populate a cache entry under a given producer step name."""
        real_key = step_name + "." + virtual_key
        self.cache[real_key] = obj
        return real_key

    def prepare_step(self, step):
        """Wire key translations so the step can read its requires/updates."""
        self.key_translations[step.name] = {}
        for req in step.requires:
            for k in self.cache:
                if k.endswith("." + req):
                    self.key_translations[step.name][req] = k
                    break
        for upd in step.updates:
            for k in self.cache:
                if k.endswith("." + upd):
                    self.key_translations[step.name][upd] = k
                    break

    def _translate_key(self, step_name, key):
        return self.key_translations.get(step_name, {}).get(key, step_name + "." + key)


# ---------------------------------------------------------------------------
# Minimal data provider for testing
# ---------------------------------------------------------------------------

class TinyDataset(torch.utils.data.Dataset):
    """10-sample random dataset for testing."""

    def __init__(self, input_shape=(1, 8, 8), num_classes=4, size=10):
        self.data = torch.randn(size, *input_shape)
        self.targets = torch.randint(0, num_classes, (size,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class TinyDataProvider(DataProvider):
    """Minimal DataProvider backed by TinyDataset."""

    def __init__(self, datasets_path="", *, seed=0,
                 input_shape=(1, 8, 8), num_classes=4, size=10):
        super().__init__(datasets_path, seed=seed)
        self._ds = TinyDataset(input_shape, num_classes, size)
        self._num_classes = num_classes

    def _get_training_dataset(self):
        return self._ds

    def _get_validation_dataset(self):
        return self._ds

    def _get_test_dataset(self):
        return self._ds

    def get_prediction_mode(self):
        return ClassificationMode(self._num_classes)

    def get_input_shape(self):
        return self._ds.data.shape[1:]

    def get_output_shape(self):
        return self._num_classes

    def get_training_batch_size(self):
        return min(4, len(self._ds))

    def get_test_batch_size(self):
        return len(self._ds)


class MockDataProviderFactory:
    """Factory that returns TinyDataProvider."""

    def __init__(self, input_shape=(1, 8, 8), num_classes=4, size=10):
        self._input_shape = input_shape
        self._num_classes = num_classes
        self._size = size
        self._provider = None

    def create(self):
        if self._provider is None:
            self._provider = TinyDataProvider(
                input_shape=self._input_shape,
                num_classes=self._num_classes,
                size=self._size,
            )
        return self._provider


# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------

def default_config():
    return {
        "device": "cpu",
        "target_tq": 4,
        "weight_bits": 8,
        "training_epochs": 1,
        "tuning_budget_scale": 1.0,
        "lr": 0.001,
        "weight_quantization": False,
        "activation_quantization": False,
        "spiking_mode": "lif",
        "firing_mode": "Default",
        "spike_generation_mode": "Deterministic",
        "thresholding_mode": "<",
        "simulation_steps": 4,
        # 0 = no sample cap (INT >= 0; the run door judges every present key since S0 amendment B).
        "max_simulation_samples": 0,
        "input_shape": (1, 8, 8),
        "num_classes": 4,
        "num_workers": 0,
    }


# ---------------------------------------------------------------------------
# Minimal model fixtures
# ---------------------------------------------------------------------------

class TinyPerceptronFlow(PerceptronFlow):
    """Tiny MLP chain for testing (64 -> 16 x hidden_layers -> 4)."""

    def __init__(self, input_shape=(1, 8, 8), num_classes=4, hidden_layers=1):
        super().__init__("cpu")
        in_features = 1
        for d in input_shape:
            in_features *= d

        self.input_activation = nn.Identity()
        self.p1 = Perceptron(16, in_features, normalization=nn.BatchNorm1d(16))
        self.hidden = nn.ModuleList(
            Perceptron(16, 16) for _ in range(max(0, hidden_layers - 1))
        )
        self.p2 = Perceptron(num_classes, 16)

        inp = InputMapper(input_shape)
        self._in_act_mapper = ModuleMapper(inp, self.input_activation)
        out = EinopsRearrangeMapper(self._in_act_mapper, "... c h w -> ... (c h w)")
        out = Ensure2DMapper(out)
        out = PerceptronMapper(out, self.p1)
        for perceptron in self.hidden:
            out = PerceptronMapper(out, perceptron)
        out = PerceptronMapper(out, self.p2)
        self._mapper_repr = ModelRepresentation(out)

    def get_perceptrons(self):
        return self._mapper_repr.get_perceptrons()

    def get_perceptron_groups(self):
        return self._mapper_repr.get_perceptron_groups()

    def get_mapper_repr(self):
        return self._mapper_repr

    def get_input_activation(self):
        return self.input_activation

    def set_input_activation(self, activation):
        self.input_activation = activation
        self._in_act_mapper.module = activation

    def forward(self, x):
        return self._mapper_repr(x)


def make_tiny_supermodel(input_shape=(1, 8, 8), num_classes=4, tq=4, hidden_layers=1):
    """Build a minimal PerceptronFlow for testing, with proper activation setup."""
    from mimarsinan.tuning.orchestration.adaptation_manager import AdaptationManager

    model = TinyPerceptronFlow(input_shape, num_classes, hidden_layers)
    for p in model.get_perceptrons():
        p.is_encoding_layer = True
        break

    am = AdaptationManager()
    cfg = default_config()
    for p in model.get_perceptrons():
        p.base_activation = LeakyGradReLU()
        p.activation = LeakyGradReLU()
        am.update_activation(cfg, p)

    model.eval()
    with torch.no_grad():
        model(torch.randn(2, *input_shape))
    return model


def make_activation_scale_stats(
    model,
    scales,
    *,
    num_batches=1,
    quantile=0.99,
    max_samples_per_batch=0,
):
    """Minimal activation-scale metadata for tests that seed pipeline cache entries."""
    layers = []
    for idx, (perceptron, scale) in enumerate(zip(model.get_perceptrons(), scales)):
        s = float(scale)
        layers.append(
            {
                "index": idx,
                "name": perceptron.name,
                "scale": s,
                "sample_count": 0,
                "active_sample_count": 0,
                "sample_min": s,
                "sample_median": s,
                "sample_max": s,
                "saturation_ratio": 0.0,
            }
        )

    scale_values = [float(s) for s in scales] or [1.0]
    return {
        "num_batches": int(num_batches),
        "quantile": float(quantile),
        "max_samples_per_batch": int(max_samples_per_batch),
        "summary": {
            "min_scale": min(scale_values),
            "median_scale": sorted(scale_values)[len(scale_values) // 2],
            "max_scale": max(scale_values),
        },
        "layers": layers,
    }


def make_tiny_ir_graph(in_dim=8, hidden_dim=4, out_dim=4):
    """Build a minimal two-core IRGraph for testing."""
    w1 = np.random.randn(in_dim + 1, hidden_dim).astype(np.float32) * 0.1
    w2 = np.random.randn(hidden_dim + 1, out_dim).astype(np.float32) * 0.1

    src1 = np.array(
        [IRSource(node_id=-2, index=i) for i in range(in_dim)]
        + [IRSource(node_id=-3, index=0)],
        dtype=object,
    )
    core1 = NeuralCore(
        id=0, name="hidden",
        input_sources=src1,
        core_matrix=w1,
        threshold=1.0,
        latency=0,
    )

    src2 = np.array(
        [IRSource(node_id=0, index=i) for i in range(hidden_dim)]
        + [IRSource(node_id=-3, index=0)],
        dtype=object,
    )
    core2 = NeuralCore(
        id=1, name="output",
        input_sources=src2,
        core_matrix=w2,
        threshold=1.0,
        latency=1,
    )

    out_sources = np.array(
        [IRSource(node_id=1, index=i) for i in range(out_dim)],
        dtype=object,
    )
    return IRGraph(nodes=[core1, core2], output_sources=out_sources)


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_pipeline(tmp_path):
    cfg = default_config()
    return MockPipeline(config=cfg, working_directory=str(tmp_path / "pipeline_cache"))

@pytest.fixture
def tiny_supermodel():
    return make_tiny_supermodel()

@pytest.fixture
def tiny_ir_graph():
    return make_tiny_ir_graph()

@pytest.fixture
def tiny_data_provider():
    return TinyDataProvider()

@pytest.fixture
def platform_constraints():
    return {
        "cores": [{"max_axons": 256, "max_neurons": 256, "count": 20}],
        "weight_bits": 8,
        "target_tq": 4,
    }


def make_scripted_run_tuner(
    pipeline, model, *, instant_fn, post_fn, ladder=False,
    target_accuracy=0.9, lr=0.001,
):
    """A SmoothAdaptationTuner driven by rate-keyed instant/post accuracy surfaces.

    Training and evaluation are stubbed deterministically (no gradients, no eval
    RNG), so ``run()`` exercises the full loop branching reproducibly. Used by the
    golden-trace and driver-equivalence tests. ``ladder=True`` is the KD-blend
    uniform-0.125-step shape (skip one-shot, growth 1.0).
    """
    from mimarsinan.tuning.orchestration.smooth_adaptation_tuner import (
        SmoothAdaptationTuner,
    )

    class _ScriptedRunTuner(SmoothAdaptationTuner):
        _skip_one_shot = ladder
        _initial_ramp_step = 0.125 if ladder else 0.5
        _ramp_step_growth = 1.0 if ladder else 1.5

        def __init__(self, p, m, t, l):
            super().__init__(p, m, t, l)
            self._applied_rate = 0.0
            self._committed_rate = 0.0
            self.trainer.validate_n_batches = lambda n: post_fn(self._applied_rate)
            self.trainer.validate = lambda: post_fn(self._committed_rate)
            self.trainer.train_steps_until_target = lambda *a, **k: None
            self.trainer.test = lambda: post_fn(1.0)

        def _update_and_evaluate(self, rate):
            self._applied_rate = rate
            return instant_fn(rate)

        def _find_lr(self):
            return 0.001

        def _after_run(self):
            self._continue_to_full_rate()
            self._committed_rate = 1.0
            return post_fn(1.0)

    return _ScriptedRunTuner(pipeline, model, target_accuracy, lr)


def override_tuning_policy(monkeypatch, **overrides):
    """Patch the TuningPolicy SSOT for one test via ``dataclasses.replace``.

    Patches the binding the cycle mixin reads at construction time, so tuners
    built after this call see the overridden policy fields."""
    import dataclasses

    from mimarsinan.tuning.orchestration import smooth_adaptation_cycle as cyc

    monkeypatch.setattr(
        cyc, "TUNING_POLICY", dataclasses.replace(cyc.TUNING_POLICY, **overrides)
    )


# ---------------------------------------------------------------------------
# Determinism + golden-trace harness (tuning refactor P0)
# ---------------------------------------------------------------------------
# These live in the root conftest (not a nested tuning conftest) so they
# auto-inherit everywhere and never shadow ``from conftest import ...``.

import contextlib  # noqa: E402
import random  # noqa: E402


def _snapshot_rng():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def _restore_rng(state):
    py_state, np_state, torch_state, cuda_states = state
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(torch_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


@pytest.fixture
def deterministic_rng():
    """Seed python/numpy/torch RNG to 0 and restore prior state on teardown.

    Opt-in (not autouse) so it never perturbs tests that do not request it.
    """
    state = _snapshot_rng()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    try:
        yield
    finally:
        _restore_rng(state)


@contextlib.contextmanager
def rng_snapshot():
    """Snapshot python/numpy/torch RNG on enter, restore on exit.

    Wrap a probe block so its random draws do not perturb the committed path's
    RNG trajectory (the spec's per-decision reproducibility, invariant I6).
    """
    state = _snapshot_rng()
    try:
        yield
    finally:
        _restore_rng(state)


_GOLDEN_NUMERIC_FIELDS = (
    "committed", "instant_acc", "pre_cycle_acc", "post_acc",
    "target", "validation_baseline", "rollback_threshold",
    "absolute_floor", "rollback_tolerance",
)


def _golden_close(a, b, atol, label):
    if a is None or b is None:
        assert a is None and b is None, f"{label}: {a!r} != {b!r}"
        return
    import math
    assert math.isclose(a, b, rel_tol=0.0, abs_tol=atol), f"{label}: {a!r} != {b!r}"


def assert_trace_matches(
    actual, golden_path, *, exact_outcomes=True,
    rate_atol=1e-9, acc_atol=1e-6, lr_rtol=1e-3,
):
    """Compare a ``DecisionTrace`` against a recorded golden file.

    With ``MIMARSINAN_RECORD_GOLDEN`` set, (re)writes the baseline instead of
    asserting — the only way goldens change. ``elapsed_sec``/``seeds`` (wall
    clock / environment) are intentionally not compared.
    """
    import math
    from mimarsinan.tuning.trace import DecisionTrace

    if os.environ.get("MIMARSINAN_RECORD_GOLDEN"):
        os.makedirs(os.path.dirname(golden_path), exist_ok=True)
        with open(golden_path, "w") as fh:
            fh.write(actual.to_json())
        pytest.skip(f"recorded golden baseline: {golden_path}")

    assert os.path.exists(golden_path), (
        f"missing golden {golden_path}; record with MIMARSINAN_RECORD_GOLDEN=1"
    )
    with open(golden_path) as fh:
        golden = DecisionTrace.from_json(fh.read())

    a, g = actual.records, golden.records
    assert len(a) == len(g), f"trace length {len(a)} != golden {len(g)}"
    for i, (ra, rg) in enumerate(zip(a, g)):
        if exact_outcomes:
            assert ra.outcome == rg.outcome, f"[{i}] outcome {ra.outcome} != {rg.outcome}"
        assert ra.cycle_index == rg.cycle_index, f"[{i}] cycle_index"
        assert ra.reached_target == rg.reached_target, f"[{i}] reached_target"
        _golden_close(ra.rate, rg.rate, rate_atol, f"[{i}] rate")
        for fld in _GOLDEN_NUMERIC_FIELDS:
            _golden_close(getattr(ra, fld), getattr(rg, fld), acc_atol, f"[{i}] {fld}")
        if ra.lr is None or rg.lr is None:
            assert ra.lr is None and rg.lr is None, f"[{i}] lr {ra.lr} != {rg.lr}"
        else:
            assert math.isclose(ra.lr, rg.lr, rel_tol=lr_rtol, abs_tol=0.0), (
                f"[{i}] lr {ra.lr} != {rg.lr}"
            )
