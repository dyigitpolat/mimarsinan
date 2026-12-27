"""The membrane leak's declaration: its forms, the semantics that admit it, the backends that run it, its records."""

from __future__ import annotations

import pytest

from mimarsinan.chip_simulation.deployment_contract import SpikingDeploymentContract
from mimarsinan.chip_simulation.membrane_leak import (
    BACKEND_LEAKS, LEAK_FORMS, LEAK_KEYS, MAX_LEAK_AMOUNT, SHIFT_LEAK, STEP_LEAK, MembraneLeak, MembraneLeakRefusal,
    legal_membrane_leaks,
)
from mimarsinan.chip_simulation.nevresim.compile_cache import policy_hash
from mimarsinan.chip_simulation.point_capability import backend_refusal_reason, sim_enable_refusals
from mimarsinan.chip_simulation.soma_axes import FIRING_GRANULARITIES
from mimarsinan.chip_simulation.soma_law import DEFAULT_SOMA_LAW, SomaLaw
from mimarsinan.chip_simulation.spiking_point import (
    HISTORICAL_WINDOW_FIRING, POINT_BASIS_KEYS, point_from_record, point_record, resolve_spiking_point, stated_point,
)
from mimarsinan.chip_simulation.window_firing import (
    FIRE_WHILE_INTEGRATING, INTEGRATE_THEN_EMIT, jointly_legal_window_firings,
)

SHIFT = {"membrane_leak": SHIFT_LEAK, "membrane_leak_amount": 2}
STEP = {"membrane_leak": STEP_LEAK, "membrane_leak_amount": 3}
STREAMED = {"spiking_family": "lif", "spiking_variant": "streamed"}
SYNCHRONIZED = {"spiking_family": "lif", "spiking_variant": "synchronized"}
WINDOWED = {**SYNCHRONIZED, "lif_window_firing": FIRE_WHILE_INTEGRATING}
PER_EVENT = {**STREAMED, "firing_granularity": "per_event", "firing_mode": "Novena", "membrane_bits": 8}


class TestTheDeclaredLeak:
    def test_a_silent_config_declares_none(self):
        assert SomaLaw.resolve({}).leak is None and SomaLaw.resolve({}).is_default_point
        assert DEFAULT_SOMA_LAW.point_tag() is None

    @pytest.mark.parametrize("keys", [SHIFT, STEP])
    def test_a_leak_makes_its_own_point(self, keys):
        law = SomaLaw.resolve(keys)
        assert law.leak == MembraneLeak(keys["membrane_leak"], keys["membrane_leak_amount"])
        assert not law.is_default_point and law.point_tag() == law.leak.tag()

    @pytest.mark.parametrize("form", LEAK_FORMS)
    def test_an_amount_outside_its_form_is_refused(self, form):
        for amount in (0, -1, MAX_LEAK_AMOUNT[form] + 1):
            with pytest.raises(MembraneLeakRefusal, match="membrane_leak_amount"):
                MembraneLeak(form, amount)

    def test_an_unknown_form_is_refused(self):
        with pytest.raises(MembraneLeakRefusal, match="no leak form"):
            SomaLaw.resolve({"membrane_leak": "exponential", "membrane_leak_amount": 1}).leak


class TestTheSemanticsThatAdmitIt:
    @pytest.mark.parametrize("config", [STREAMED, WINDOWED, PER_EVENT])
    @pytest.mark.parametrize("keys", [SHIFT, STEP])
    def test_streamed_and_re_encoded_lif_admit_a_leak(self, config, keys):
        assert resolve_spiking_point({**config, **keys}).soma_law.leak is not None

    @pytest.mark.parametrize("config", [SYNCHRONIZED, {**SYNCHRONIZED, "lif_window_firing": INTEGRATE_THEN_EMIT}])
    def test_integrate_then_emit_is_refused_with_its_reason(self, config):
        """Declared, or the default a silent synchronized document holds."""
        with pytest.raises(MembraneLeakRefusal, match="depends on the steps at which the inputs arrive"):
            resolve_spiking_point({**config, **SHIFT})

    def test_synchronized_ttfs_is_refused_with_its_reason(self):
        with pytest.raises(MembraneLeakRefusal, match="depends on the steps at which the inputs arrive"):
            resolve_spiking_point({"spiking_family": "ttfs", "spiking_variant": "synchronized", **STEP})

    @pytest.mark.parametrize("config", [{"spiking_family": "ttfs", "spiking_variant": v}
                                        for v in ("cascaded", "analytical", "quantized")] + [{"core_semantics": "mvm"}])
    def test_every_other_semantics_is_refused_by_name(self, config):
        assert legal_membrane_leaks(config) == ("none",)
        with pytest.raises(MembraneLeakRefusal, match="is refused"):
            resolve_spiking_point({**config, **SHIFT})

    def test_the_joint_table_of_the_window_firing_reads_the_leak(self):
        assert jointly_legal_window_firings(SomaLaw.resolve(SHIFT)) == (FIRE_WHILE_INTEGRATING,)
        assert INTEGRATE_THEN_EMIT in jointly_legal_window_firings(SomaLaw.resolve({}))

    def test_a_holder_that_states_its_point_is_judged_too(self):
        with pytest.raises(MembraneLeakRefusal):
            stated_point({**SYNCHRONIZED}, window_firing=INTEGRATE_THEN_EMIT, soma_law=SomaLaw.resolve(SHIFT))
        assert stated_point({**SYNCHRONIZED}, window_firing=HISTORICAL_WINDOW_FIRING,
                            soma_law=SomaLaw.resolve(SHIFT)).soma_law.leak is not None


class TestTheBackends:
    @pytest.mark.parametrize("backend,config,keys,runs", [
        ("hcm", STREAMED, SHIFT, True), ("hcm", PER_EVENT, STEP, True), ("nevresim", STREAMED, SHIFT, True),
        ("nevresim", STREAMED, STEP, True), ("nevresim", PER_EVENT, STEP, False), ("odin_rtl", PER_EVENT, STEP, True),
        ("odin_rtl", PER_EVENT, SHIFT, False), ("odin_fpga", PER_EVENT, STEP, False),
        ("odin_hacc", PER_EVENT, STEP, False), ("sanafe", STREAMED, STEP, False), ("loihi", STREAMED, SHIFT, False),
        ("lava", STREAMED, SHIFT, False), ("training", STREAMED, SHIFT, False),
    ])
    def test_a_backend_runs_the_leaks_its_row_names(self, backend, config, keys, runs):
        reason = backend_refusal_reason(backend, resolve_spiking_point({**config, **keys}))
        assert (reason is None) is runs
        assert runs or "membrane_leak" in reason
        assert backend == "training" or backend_refusal_reason("hcm", resolve_spiking_point(config)) is None

    def test_the_reference_executor_runs_every_form_at_every_granularity(self):
        assert BACKEND_LEAKS["hcm"] == {(g, form) for g in FIRING_GRANULARITIES for form in LEAK_FORMS}

    def test_a_backend_without_the_leak_derives_off_by_its_name(self):
        refusals = sim_enable_refusals(resolve_spiking_point({**STREAMED, **SHIFT}))
        assert refusals["enable_nevresim_simulation"] is None
        assert "membrane_leak" in refusals["enable_sanafe_simulation"]

    def test_the_compile_cache_tells_the_leaks_apart(self):
        common = dict(spiking_mode="lif", spike_generation_mode="Uniform", firing_mode="Default",
                      thresholding_mode="<=", weight_type_name="int", threshold_type_name="int", simulation_length=4,
                      latency=1)
        keys = [policy_hash(**common, soma_law=SomaLaw.resolve(k)) for k in ({}, SHIFT, STEP)]
        assert len(set(keys)) == 3 and keys[0] == policy_hash(**common)


class TestItsRecords:
    def test_a_stored_point_reads_back_and_a_leakless_one_is_as_before(self):
        plain = point_record(resolve_spiking_point(STREAMED))
        assert not set(LEAK_KEYS) & set(plain["soma_law"])
        assert point_from_record(plain) == resolve_spiking_point(STREAMED)
        leaking = resolve_spiking_point({**STREAMED, **STEP})
        assert point_from_record(point_record(leaking)) == leaking

    def test_a_stored_leak_without_its_amount_is_refused(self):
        record = point_record(resolve_spiking_point({**STREAMED, **STEP}))
        del record["soma_law"]["membrane_leak_amount"]
        with pytest.raises(ValueError, match="holds exactly"):
            point_from_record(record)

    def test_every_backend_enable_derives_from_the_leak_keys(self):
        assert set(LEAK_KEYS) <= set(POINT_BASIS_KEYS)

    def test_the_contract_carries_the_leak(self):
        config = {**STREAMED, **SHIFT, "spiking_mode": "lif", "simulation_steps": 4,
                  "cores": [{"max_axons": 8, "max_neurons": 8, "count": 1, "has_bias": True}]}
        contract = SpikingDeploymentContract.from_pipeline_config(config)
        assert contract.soma_law().leak == contract.spiking_point().soma_law.leak == MembraneLeak(SHIFT_LEAK, 2)
