"""A run with attention on the cores starts again from its stored files, at Soft Core Mapping and at Hard Core Mapping,
and reaches the program, the certificates and the accuracy of the uninterrupted run. The network it reads back is the
one Normalization Fusion stored, which reads no readout law; the operand certificate compares the network under the
program's laws."""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path

import pytest

from conftest import MockDataProviderFactory

from mimarsinan.pipelining.session import PipelineSession

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "integer_value", "mvm_int_readout_lenet5.json")
STAMPED = "[ValueTwinCertificate] the stored network reads the laws of the stored program"


def _config(tmp_path, has_bias):
    config = json.load(open(FIXTURE, encoding="utf-8"))
    config.update(generated_files_path=str(tmp_path), device="cpu", data_provider_name="CIFAR10_DataProvider")
    config["platform_constraints"].update(
        cores=[{"max_axons": 256, "max_neurons": 256, "count": 400, "has_bias": has_bias},
               {"max_axons": 256, "max_neurons": 255, "count": 64, "has_bias": has_bias,
                "operand": {"payload_bits": 8, "write_source": "host"}}],
        max_axons=256, max_neurons=256, has_bias=has_bias, readout_ranges="per_consumer_group",
        readout_law={"adc_bits": 32, "range": "calibrated", "mult_bits": 24, "output_law": "identity"})
    config["deployment_parameters"].update({
        "model_type": "vit_lite_cct", "pruning": False, "onchip_majority_gate": False,
        "model_config": {"patch_size": 4, "embed_dim": 8, "depth": 1, "num_heads": 2, "mlp_ratio": 2.0},
        "num_workers": 0, "batch_size": 16, "training_epochs": 1, "tuning_budget_scale": 0.05,
        "pretrain_floor_chance_multiple": 0, "degradation_tolerance": 0.9})
    return config


def _run(config, data, **steps):
    session = PipelineSession.from_config({**copy.deepcopy(config), **steps}, data_provider_factory=data)
    try:
        session.run()
        return Path(session.parsed.working_directory)
    finally:
        session.finish()


def _outcome(directory):
    record = json.loads((directory / "deployment_record.json").read_text())
    detail = [json.loads(c["detail"])["conditions"] for c in record["accuracy"]["certificates"]
              if c["name"].startswith("static")]
    return {"schedule": record["schedule"], "metric": record["accuracy"]["deployed"]["metric"], "static": detail}


@pytest.mark.parametrize("has_bias", [True, False], ids=["bias_register", "bias_row"])
def test_a_run_with_attention_on_the_cores_starts_again_from_its_stored_files(tmp_path, capsys, has_bias):
    data = MockDataProviderFactory(input_shape=(3, 8, 8), num_classes=10, size=64)  # one set for every session
    config = _config(tmp_path / "whole", has_bias)
    whole = _run(config, data)
    out = capsys.readouterr().out
    assert "PASS operand program R (NF/SCM): 0/" in out and STAMPED not in out
    expected = _outcome(whole)
    for start in ("Soft Core Mapping", "Hard Core Mapping"):
        again = tmp_path / start.replace(" ", "_")
        shutil.copytree(whole.parent, again)
        (again / whole.name / "deployment_record.json").unlink()
        directory = _run({**config, "generated_files_path": str(again)}, data, start_step=start)
        out = capsys.readouterr().out
        assert out.index(f"Running '{start}'") == out.index("Running '"), "the run starts at the requested step"
        assert STAMPED in out and "PASS operand program R (NF/SCM): 0/" in out
        assert _outcome(directory) == expected
