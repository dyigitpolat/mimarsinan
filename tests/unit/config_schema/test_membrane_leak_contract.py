"""The run door's rules for a declared membrane leak, and its rows in the registry."""

from __future__ import annotations

import pytest

import mimarsinan.config_schema.derivation.membrane_leak as rules
from mimarsinan.chip_simulation.membrane_leak import LEAK_KEYS, SHIFT_LEAK, STEP_LEAK
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.config_schema.defaults import CONFIG_KEYS_SET, DEFAULT_DEPLOYMENT_PARAMETERS
from mimarsinan.config_schema.derivation.soma import (
    enforce_soma_axes_contract, fold_soma_axes, soma_contract_error_rows)
from mimarsinan.config_schema.recipe_fold import _soma_law_denies_membrane_readout
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import FUNCTION_BEARING

STREAMED = {"spiking_family": "lif", "spiking_variant": "streamed", "weight_bits": 8}
RE_ENCODING = {"spiking_family": "lif", "spiking_variant": "synchronized", "weight_bits": 8,
               "lif_window_firing": "fire_while_integrating"}
PER_EVENT = {"firing_granularity": "per_event", "cores": [{"max_axons": 64, "max_neurons": 64, "has_bias": False}]}
SHIFT = {"membrane_leak": SHIFT_LEAK, "membrane_leak_amount": 2}


def test_the_leak_is_a_computation_parameter_and_off_by_default():
    for key in LEAK_KEYS:
        assert REGISTRY[key].decision_class == FUNCTION_BEARING
        assert key in CONFIG_KEYS_SET and key not in DEFAULT_DEPLOYMENT_PARAMETERS
    dp = dict(STREAMED)
    fold_soma_axes(dp)
    assert not set(LEAK_KEYS) & set(dp)
    enforce_soma_axes_contract(dp)


@pytest.mark.parametrize("form,amount", [(SHIFT_LEAK, 2), (STEP_LEAK, 5)])
@pytest.mark.parametrize("point", [STREAMED, RE_ENCODING, {**STREAMED, **PER_EVENT}],
                         ids=["streamed", "re_encoding", "streamed_per_event"])
def test_a_pipeline_run_accepts_a_leak_where_the_program_runs_one(point, form, amount):
    config = {**point, "membrane_leak": form, "membrane_leak_amount": amount}
    enforce_soma_axes_contract(config)
    assert not soma_contract_error_rows(config, {})


@pytest.mark.parametrize("config,key,match", [
    ({"membrane_leak": SHIFT_LEAK}, "membrane_leak_amount", "needs membrane_leak_amount"),
    ({"membrane_leak": SHIFT_LEAK, "membrane_leak_amount": 32}, "membrane_leak_amount", r"\[1, 31\]"),
    ({"membrane_leak_amount": 3}, "membrane_leak_amount", "without a leak"),
    ({**SHIFT, "spiking_variant": "synchronized"}, "membrane_leak", "arrive"),
    ({**SHIFT, **RE_ENCODING, "lif_window_firing": "integrate_then_emit"}, "membrane_leak", "arrive"),
    ({**SHIFT, "spiking_family": "ttfs", "spiking_variant": "cascaded"}, "membrane_leak", "ramp"),
    ({**SHIFT, "spiking_family": "ttfs", "spiking_variant": "analytical"}, "membrane_leak", "closed form"),
    ({**SHIFT, "spiking_family": "ttfs", "spiking_variant": "quantized"}, "membrane_leak", "closed form"),
    ({**SHIFT, "core_semantics": "mvm"}, "membrane_leak", "no membrane"),
    ({**SHIFT, "spiking_family": "ttfs", "spiking_variant": "synchronized"}, "membrane_leak", "arrive"),
    ({**SHIFT, "pipeline_mode": "vanilla"}, "membrane_leak", "float weights"),
])
def test_each_rule_refuses_by_its_key(config, key, match):
    with pytest.raises(ValueError, match=match):
        enforce_soma_axes_contract({**STREAMED, **config})
    rows = soma_contract_error_rows({**STREAMED, **config}, {})
    assert key in [row["key"] for row in rows] and all(row["remedies"] for row in rows)


def test_a_leak_the_training_forward_does_not_run_is_refused_by_name(monkeypatch):
    """The run would adapt its network under another function than its program computes."""
    monkeypatch.setattr(rules, "runs_leak", lambda backend, _granularity, _form: backend != "training")
    with pytest.raises(ValueError, match="training forward"):
        enforce_soma_axes_contract({**STREAMED, "membrane_leak": STEP_LEAK, "membrane_leak_amount": 1})


def test_the_membrane_readout_is_denied():
    assert "membrane_leak" in _soma_law_denies_membrane_readout(SomaLaw.resolve(SHIFT))
    assert _soma_law_denies_membrane_readout(SomaLaw.resolve({})) is None
