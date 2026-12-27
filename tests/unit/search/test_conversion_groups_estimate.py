"""The estimate prices NeuRRAM and HERMES-64 at their declared converters: the conversion groups and the cells' write
error are declarations beside the price, and only a built plan is judged on a split conversion."""

from __future__ import annotations

import copy

import pytest

from mimarsinan.config_schema.registry.declaration_judge import run_door_errors
from mimarsinan.mapping.support.conversion_groups import conversion_row_errors, declared_conversion_rows

from unit.mapping.residency.executed import templates as TV
from unit.search.test_search_route_packaging import _problem

#: (template, rows of its cores, its converter, its cell error): t0_68 is NeuRRAM, t0_66 HERMES-64.
CHIPS = {"neurram": ("t0_68", 128, 4), "hermes_64": ("t0_66", 256, 12)}


def _objectives(config: dict) -> dict:
    values = _problem(config).evaluate({"model_config": {}, "platform_constraints": {}})
    return {k: v for k, v in values.items() if "accuracy" not in k}


@pytest.mark.parametrize("chip", sorted(CHIPS))
def test_the_estimate_of_a_narrow_converter_stands_and_the_declarations_do_not_move_it(chip):
    template, rows, bits = CHIPS[chip]
    config = copy.deepcopy(TV.resolve(template))
    config["readout_law"] = {**config["readout_law"], "adc_bits": bits}
    want = _objectives(config)
    assert want and any(v for v in want.values())
    declared = copy.deepcopy(config)
    declared["readout_law"]["conversion_rows"] = rows
    for core in declared["cores"]:
        core["cell_error"] = {"description": chip}
    assert run_door_errors(declared) == [] and declared_conversion_rows(declared) == rows
    assert _objectives(declared) == want


def test_a_core_type_of_other_rows_is_refused_at_the_door():
    platform = {"core_semantics": "mvm", "activation_bits": 4, "weight_bits": 4,
                "readout_law": {"adc_bits": 6, "mult_bits": 24, "range": "calibrated", "conversion_rows": 256},
                "cores": [{"max_axons": 256, "max_neurons": 64, "count": 1, "has_bias": True},
                          {"max_axons": 512, "max_neurons": 64, "count": 1, "has_bias": True}]}
    named = run_door_errors(platform)
    assert len(named) == 1 and "cores[1] has max_axons 512" in named[0]
    platform["cores"][1]["max_axons"] = 256
    assert run_door_errors(platform) == []
    platform["readout_law"].pop("conversion_rows")
    assert conversion_row_errors(platform) == []
