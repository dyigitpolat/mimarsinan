"""The per-layer deployment plan as a search problem: one yes/no locus per bank-backed layer, whose corners are the two
settings of position_multiplexing, declared through the cost-only mask multiplexed_layers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes
from mimarsinan.search.problem import CandidateInfeasibleError
from mimarsinan.search.problems.deployment_plan import (
    PLAN_OBJECTIVES, DeploymentPlanProblem, PlanCost, corner_configs, layer_facts, layer_pass_census,
    plan_declaration, plan_typed_space, shared_layers)

CORES = [LayoutHardCoreType(48, 32, 16)]


def _bank(bank, n, perceptron, axons=10, neurons=6):
    return [LayoutSoftCoreSpec(axons, neurons, latency_tag=0, segment_id=0, bank_id=bank, perceptron_index=perceptron,
                               name=f"L{perceptron}_pos{i}") for i in range(n)]


SPECS = _bank(0, 4, perceptron=0) + _bank(1, 3, perceptron=1, axons=40, neurons=20) + [
    LayoutSoftCoreSpec(8, 8, latency_tag=0, segment_id=0, name="owned")]
LAYERS = layer_facts(SPECS, 32, 32)  # the facts on 32 x 32 cores: layer 1's kernel spans two


def _config(*on):
    return {f.locus: f.layer in on for f in LAYERS}


class TestTheLayerFacts:
    def test_one_row_per_bank_backed_perceptron_with_its_positions_and_tiles(self):
        assert [(f.layer, f.positions, f.banks, f.tiles_per_copy, f.tiles_unrolled) for f in LAYERS] == [
            (0, 4, 1, 1, 4), (1, 3, 1, 2, 6)]
        assert LAYERS[1].fan_in == 40 and LAYERS[1].locus == "share_1"

    def test_an_owned_core_is_no_layer_of_the_space(self):
        assert all(f.name != "owned" for f in LAYERS)


class TestTheDeclaration:
    def test_no_layer_shared_is_the_key_absent(self):
        assert plan_declaration(_config(), LAYERS) == {}

    def test_every_layer_shared_is_the_key_true_with_no_mask(self):
        assert plan_declaration(_config(0, 1), LAYERS) == {"position_multiplexing": True}

    def test_a_partial_set_declares_the_mask(self):
        assert plan_declaration(_config(1), LAYERS) == {"position_multiplexing": True, "multiplexed_layers": [1]}
        assert shared_layers(_config(1), LAYERS) == (1,)

    def test_an_extra_yes_no_key_rides_along_only_under_multiplexing(self):
        cfg = {**_config(0), "pipelined_multiplexing": True}
        assert plan_declaration(cfg, LAYERS, ("pipelined_multiplexing",))["pipelined_multiplexing"] is True
        assert plan_declaration({**_config(), "pipelined_multiplexing": True}, LAYERS,
                                ("pipelined_multiplexing",)) == {}

    def test_every_key_a_plan_sets_is_cost_only(self):
        for key in ("position_multiplexing", "multiplexed_layers", "pipelined_multiplexing"):
            assert str(REGISTRY[key].decision_class) == COST_ONLY

    @pytest.mark.parametrize("on", [(), (0,), (1,), (0, 1)])
    def test_the_declaration_plans_what_the_planner_plans_for_that_mask(self, on):
        declared = plan_declaration(_config(*on), LAYERS)
        mask = declared.get("multiplexed_layers")
        plan = plan_program_passes(SPECS, CORES, max_schedule_passes=64,
                                   position_multiplexing=declared.get("position_multiplexing"),
                                   multiplexed_layers=None if mask is None else tuple(mask))
        explicit = plan_program_passes(SPECS, CORES, max_schedule_passes=64, position_multiplexing=True,
                                       multiplexed_layers=tuple(on))
        assert plan == explicit


def _pricer(calls, refuse=None):
    def price(declared):
        calls.append(dict(declared))
        if refuse is not None and declared.get("multiplexed_layers") == refuse:
            return PlanCost(refusal="PositionMultiplexingError: segment needs 9 passes, above max_schedule_passes 8")
        n = len(declared.get("multiplexed_layers", [0, 1] if declared else []))
        return PlanCost(objectives={name: float(n + 1) for name, _ in PLAN_OBJECTIVES},
                        terms={"host_time_share": 0.1}, per_layer={0: {"passes": 2, "written_mb": 0.5}})
    return price


class TestTheProblem:
    def test_a_repeated_plan_is_priced_once(self):
        calls = []
        problem = DeploymentPlanProblem(LAYERS, _pricer(calls))
        assert problem.evaluate(_config(1)) == problem.evaluate(_config(1))
        assert len(calls) == 1 and [o.goal for o in problem.objectives] == ["min"] * len(PLAN_OBJECTIVES)

    def test_a_planner_refusal_is_the_named_feedback(self):
        problem = DeploymentPlanProblem(LAYERS, _pricer([], refuse=[1]))
        with pytest.raises(CandidateInfeasibleError, match="max_schedule_passes"):
            problem.evaluate(_config(1))
        assert problem.constraint_violation(_config(1)) == 1.0 and problem.constraint_violation(_config(0)) == 0.0

    def test_a_missing_or_non_bool_locus_is_refused_by_name(self):
        problem = DeploymentPlanProblem(LAYERS, _pricer([]))
        assert "share_1" in problem.validate_detailed({"share_0": True}).error_message
        assert not problem.validate({"share_0": 1, "share_1": False})

    def test_the_meta_carries_the_terms_and_the_choice_per_layer(self):
        meta = DeploymentPlanProblem(LAYERS, _pricer([])).meta(_config(0))
        assert meta["terms"]["host_time_share"] == 0.1
        assert meta["per_layer"]["share_0"] == {"shared": True, "passes": 2, "written_mb": 0.5}
        assert meta["declaration"] == {"position_multiplexing": True, "multiplexed_layers": [0]}

    def test_a_network_without_banks_has_no_plan_space(self):
        with pytest.raises(ValueError, match="no bank-backed layer"):
            DeploymentPlanProblem((), _pricer([]))


class TestTheTypedSpace:
    def test_one_yes_no_ladder_per_layer_seeded_with_both_key_settings(self):
        space = plan_typed_space(LAYERS, prose="A chip of 16 cores, batch 1.", evaluation="planner and estimate",
                                 extra_keys=("pipelined_multiplexing",))
        assert [lad.name for lad in space.ladders] == ["share_0", "share_1", "pipelined_multiplexing"]
        assert all(lad.values == (False, True) for lad in space.ladders) and space.cells() == 8
        assert list(space.seeds) == list(corner_configs(LAYERS, ("pipelined_multiplexing",)))
        assert "3 output positions" in space.ladder("share_1").card()
        assert "Pipelined" in space.ladder("pipelined_multiplexing").card()
        spec = space.to_spec()
        assert spec["prose"].startswith("A chip of 16 cores") and "bit-identical" in spec["prose"]


def test_the_layer_census_shares_a_written_pass_over_its_layers():
    passes = [((0, 0), (4, 1)), ((1, 0),)]
    programs = [SimpleNamespace(resident=False, schedule_resident_cores=None, core_cells=(60, 1600)),
                SimpleNamespace(resident=True, schedule_resident_cores=None, core_cells=(60,))]
    census = layer_pass_census(passes, programs, SPECS)
    assert census[0] == {"passes": 2, "written_cells": 830.0}
    assert census[1] == {"passes": 1, "written_cells": 830.0}
