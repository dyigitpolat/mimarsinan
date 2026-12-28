"""A pipeline run accepts a membrane leak where its program runs one, under streamed LIF and under synchronized LIF that
fires while integrating: the network is trained, projected, mapped and certified with it, and refused by name where the
neuron integrates its window before it emits."""

from __future__ import annotations

import json

import pytest

from conftest import MockDataProviderFactory

from mimarsinan.pipelining.session import PipelineSession

POINTS = {"streamed": {"spiking_variant": "streamed"},
          "re_encoding": {"spiking_variant": "synchronized", "lif_window_firing": "fire_while_integrating"}}
LEAKS = {"shift": {"membrane_leak": "arithmetic_shift", "membrane_leak_amount": 2},
         "step": {"membrane_leak": "constant_step", "membrane_leak_amount": 6}}


def _config(tmp_path, *declared):
    core = {"max_axons": 128, "max_neurons": 64, "count": 40, "has_bias": True}
    parameters = {
        "lr": 0.003, "tuning_budget_scale": 0.05, "degradation_tolerance": 0.9, "model_config_mode": "user",
        "hw_config_mode": "fixed", "model_type": "simple_mlp",
        "model_config": {"mlp_width_1": 32, "mlp_width_2": 24}, "batch_size": 16, "num_workers": 0,
        "max_simulation_samples": 8, "allow_scheduling": False, "spiking_family": "lif",
        "encoding_layer_placement": "subsume", "weight_quantization": True, "training_epochs": 1,
        "endpoint_floor_steps": 8, "pretrain_floor_chance_multiple": 0, "onchip_majority_gate": False,
        "enable_nevresim_simulation": False, "enable_sanafe_simulation": False, "enable_loihi_simulation": False,
        "spike_count_parity_samples": 4}
    for block in declared:
        parameters.update(block)
    return {"seed": 1, "pipeline_mode": "phased", "experiment_name": "leak", "generated_files_path": str(tmp_path),
            "data_provider_name": "MNIST_DataProvider", "device": "cpu",
            "platform_constraints": {"cores": [core], "max_axons": 128, "max_neurons": 64, "has_bias": True,
                                     "target_tq": 8, "simulation_steps": 8, "weight_bits": 8},
            "deployment_parameters": parameters, "start_step": None, "stop_step": None,
            "target_metric_override": None}


def _session(config):
    return PipelineSession.from_config(config, data_provider_factory=MockDataProviderFactory(
        input_shape=(1, 8, 8), num_classes=4, size=64))


@pytest.mark.parametrize("point,leak", [("streamed", "shift"), ("re_encoding", "step")])
def test_a_run_with_a_leak_reaches_a_certified_program(tmp_path, capsys, point, leak):
    session = _session(_config(tmp_path, POINTS[point], LEAKS[leak]))
    try:
        session.run()
        directory = session.parsed.working_directory
    finally:
        session.finish()
    out = capsys.readouterr().out
    form = LEAKS[leak]["membrane_leak"]
    assert f"[LIF Adaptation] membrane_leak='{form}' counts integer units" in out
    assert "exact=1.000000 max|dcount|=0" in out, "the packed program counts as the identity program"
    assert f"[SpikeTransientReport] SKIP under membrane_leak='{form}'" in out
    static = json.load(open(f"{directory}/static_program_check.json", encoding="utf-8"))
    assert static["violated"] == {"theorem1": [], "proposition2": []}
    assert static["theorem1"].startswith("established on the program against the IR at unbounded geometry")
    record = json.load(open(f"{directory}/deployment_record.json", encoding="utf-8"))
    assert form in json.dumps(record["identity"])


def test_a_run_that_integrates_before_it_emits_refuses_the_leak(tmp_path):
    with pytest.raises(ValueError, match="membrane_leak='arithmetic_shift' is refused.*integrates its whole window"):
        _session(_config(tmp_path, {"spiking_variant": "synchronized"}, LEAKS["shift"]))  # the declared default firing
    with pytest.raises(ValueError, match="lif_window_firing='integrate_then_emit' is not legal here"):
        _session(_config(tmp_path, {**POINTS["re_encoding"], "lif_window_firing": "integrate_then_emit"},
                         LEAKS["shift"]))
