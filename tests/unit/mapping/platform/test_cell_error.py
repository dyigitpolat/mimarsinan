"""The shipped cell-error descriptions and the error law of a core type's weights."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from mimarsinan.config_schema.registry.declaration_judge import run_door_errors
from mimarsinan.mapping.platform.cell_error import (
    CellErrorError, cell_error_errors, declared_cell_error, load_cell_error, refuse_pipeline_run, shipped_cell_errors,
)
from mimarsinan.mapping.platform.cell_error import description as D


def _file(name: str) -> dict:
    return json.loads((D._DESCRIPTIONS / f"{name}.json").read_text(encoding="utf-8"))


def _core(**error) -> dict:
    return {"max_axons": 256, "max_neurons": 64, "count": 4, "has_bias": True, "cell_error": error}


class TestTheShippedDescriptions:
    def test_the_two_published_chips_ship(self):
        assert shipped_cell_errors() == ("hermes_64", "neurram")

    def test_neurram_states_the_values_its_paper_prints(self):
        """Methods: 40 and 1 uS, 3 iterations, "about 2 uS, a 29% decrease" of "about 2.8 uS"; the maximum std "about
        4 uS"; "most of the change happens within a short time window"."""
        d = load_cell_error("neurram")
        assert (d.kind, d.g_min, d.g_max) == ("conductance_pair", 1.0, 40.0)
        assert d.iteration_factor == pytest.approx(1 - 0.29, abs=0.01)
        day, fresh = d.curve("one_day"), d.curve("fresh")
        assert max(day.std) == pytest.approx(4.2, abs=0.1) and (day.age_s, fresh.age_s) == (86400.0, 0.1)
        assert all(a > b for a, b in zip(day.std, fresh.std)) and d.curve().name == "one_day"

    def test_hermes_states_its_printed_curve_on_both_signs(self):
        curve = load_cell_error("hermes_64").curve()
        assert curve.age_s is None and curve.target[0] < -0.9 and curve.target[-1] > 0.9
        assert min(curve.std) == pytest.approx(0.017, abs=0.001) and max(curve.std) == pytest.approx(0.081, abs=0.001)

    def test_both_chips_drive_signed_inputs_and_quote_it(self):
        for name in shipped_cell_errors():
            assert load_cell_error(name).input_drive == "signed"
            assert any(s["states"] == "input_drive.kind" for s in _file(name)["sources"])

    def test_an_unpublished_curve_and_an_unknown_chip_are_refused_by_name(self):
        with pytest.raises(CellErrorError, match="publishes no curve 'fresh'"):
            load_cell_error("hermes_64").curve("fresh")
        with pytest.raises(CellErrorError, match="no cell-error description 'isaac'"):
            load_cell_error("isaac")


FAULTS = {
    "an unknown field": (lambda d: d.update(sigma=1), "unknown fields"),
    "no source": (lambda d: d.update(sources=[]), "sources is empty"),
    "a source without its quote": (lambda d: d["sources"][0].pop("quote"), "its quote"),
    "no reading error": (lambda d: d.pop("reading_error"), "missing fields"),
    "targets out of order": (lambda d: d["curves"]["one_day"]["target"].reverse(), "must increase"),
    "a std short": (lambda d: d["curves"]["one_day"]["std"].pop(), "one finite std per target"),
    "a negative std": (lambda d: d["curves"]["one_day"]["std"].__setitem__(0, -1.0), "negative"),
    "an unstated age without a note": (lambda d: d["curves"]["one_day"].update(age_s=None), "needs a note"),
    "a scale per core": (lambda d: d["encoding"].update(full_scale="core_max"), "one scale per layer"),
    "an empty conductance range": (lambda d: d["encoding"].update(g_min=40.0), "g_min < g_max"),
    "no input drive": (lambda d: d.pop("input_drive"), "missing fields"),
    "an unknown input drive": (lambda d: d["input_drive"].update(kind="ternary"), "input_drive.kind must be one of"),
    "iterations without a std": (lambda d: d["programming"].update(iterations=30), "std_by_iterations"),
    "another chip's name": (lambda d: d.update(name="other"), "states the name"),
    "another version": (lambda d: d.update(format_version=2), "format_version 2 is not 1"),
    "a version that only equals one": (lambda d: d.update(format_version=1.0), "format_version 1.0 is not 1"),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_faulty_description_is_refused_by_name(fault):
    data = copy.deepcopy(_file("neurram"))
    D.description_from(data, name="neurram")
    edit, message = FAULTS[fault]
    edit(data)
    with pytest.raises(CellErrorError, match=message):
        D.description_from(data, name="neurram")


class TestTheLaw:
    def test_a_pair_adds_the_errors_of_its_two_cells(self):
        law = declared_cell_error(_core(description="neurram", curve="one_day"))
        d = load_cell_error("neurram")
        std = d.curve("one_day").at(np.array([1.0, 1.0 + 39.0 * 3 / 7, 40.0]))
        want = np.sqrt(std ** 2 + std[0] ** 2) * d.iteration_factor / 39.0 * 7
        assert np.allclose(law.std_of_codes(np.array([0, -3, 7]), 7, rewritten=False), want)

    def test_a_weight_curve_reads_the_signed_share_of_the_largest_weight(self):
        law = declared_cell_error(_core(description="hermes_64"))
        curve = load_cell_error("hermes_64").curve()
        assert np.allclose(law.std_of_codes(np.array([-5, 2]), 5, rewritten=True), curve.at(np.array([-1.0, 0.4])) * 5)

    def test_the_scale_is_the_layers(self):
        """The error in weight units grows with the layer's largest weight, and a code beyond it is refused."""
        law = declared_cell_error(_core(description="neurram"))
        assert law.std_of_codes(np.array([0]), 7, rewritten=False) == pytest.approx(
            law.std_of_codes(np.array([0]), 1, rewritten=False) * 7)
        with pytest.raises(CellErrorError, match="do not fit"):
            law.std_of_codes(np.array([7]), 5, rewritten=False)

    def test_rewritten_cells_take_their_own_curve_where_one_is_declared(self):
        same = declared_cell_error(_core(description="neurram", curve="one_day"))
        aged = declared_cell_error(_core(description="neurram", curve="one_day", rewritten_curve="fresh"))
        codes = np.arange(8)
        assert not same.ages and aged.ages
        assert np.array_equal(same.std_of_codes(codes, 7, rewritten=True), same.std_of_codes(codes, 7, rewritten=False))
        assert (aged.std_of_codes(codes, 7, rewritten=True) < aged.std_of_codes(codes, 7, rewritten=False)).all()

    def test_an_absent_field_is_an_ideal_array(self):
        assert declared_cell_error({"max_axons": 256}) is None and cell_error_errors([{"max_axons": 256}]) == []


class TestTheDoors:
    BASE = {"core_semantics": "mvm", "activation_bits": 4, "weight_bits": 4}

    def test_a_shipped_error_passes_and_an_unknown_one_is_named(self):
        assert run_door_errors({**self.BASE, "cores": [_core(description="neurram", curve="fresh")]}) == []
        named = run_door_errors({**self.BASE, "cores": [_core(description="neurram", curve="week")]})
        assert len(named) == 1 and "cores[0].cell_error" in named[0] and "no curve 'week'" in named[0]

    def test_a_malformed_value_is_the_schemas_to_name(self):
        named = run_door_errors({**self.BASE, "cores": [_core(curve="fresh")]})
        assert len(named) == 1 and "description" in named[0]

    def test_spiking_cores_and_a_deployment_run_refuse_it(self):
        core = _core(description="neurram")
        assert any("spiking cores" in e for e in run_door_errors({"cores": [core]}))
        with pytest.raises(CellErrorError, match="computes ideal arrays"):
            refuse_pipeline_run([core])
        refuse_pipeline_run([{"max_axons": 256}])
