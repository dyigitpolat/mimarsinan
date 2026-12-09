"""The toolchain's search space as AgentEvolve ladders: rungs, cards, fixed values, seed and the codec round trip."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from mimarsinan.pipelining.core.platform_constraints_resolver import build_platform_constraints_resolved
from mimarsinan.search.optimizers.agent_evolve_package.ladder_codec import (
    LadderCodec, LadderProblem, declared_platform_seed)
from mimarsinan.search.optimizers.agent_evolve_package.toolchain_space import (
    MAX_RUNGS, ladder_rungs, run_fixed_values, typed_space_from_description)
from mimarsinan.search.option_axes import build_option_axes
from mimarsinan.search.problems.joint.problem import JointArchHwProblem
from mimarsinan.search.search_space_description import CORE_DIM_GRANULARITY, SearchSpaceDescription

_DECLARED = {
    "cores": [{"max_axons": 250, "max_neurons": 256, "count": 40}],
    "weight_bits": 5,
    "max_schedule_passes": 8,
    "encoding_layer_placement": "subsume",
    "pruning_fraction": 0.0,
}
_MODEL = {"mlp_width_1": 16, "mlp_width_2": 16, "base_activation": "ReLU"}


def _description(mode="hardware", arch_options=(), **arch_cfg):
    cfg = {"num_core_types": 1, "core_axons_bounds": [64, 2048], "core_neurons_bounds": [60, 1000],
           "core_count_bounds": [1, 500], **arch_cfg}
    return SearchSpaceDescription.from_arch_search(search_mode=mode, arch_options=list(arch_options),
                                                   arch_cfg=cfg, target_tq=4, weight_bits=5)


def _problem(description, axes=None, **over):
    def resolve(overlay):
        return build_platform_constraints_resolved({**_DECLARED, **dict(overlay)})

    kwargs = dict(
        data_provider_factory=None, device="cpu", input_shape=(1, 8, 8), num_classes=4, target_tq=4, lr=1e-3,
        search_mode=description.search_mode, platform_resolver=resolve,
        num_core_types=description.num_core_types, core_axons_bounds=description.core_axons_bounds,
        core_neurons_bounds=description.core_neurons_bounds, core_count_bounds=description.core_count_bounds,
        arch_options=description.arch_options, model_config_assembler=lambda raw: {**_MODEL, **raw},
        fixed_model_config=dict(_MODEL) if description.search_mode == "hardware" else None,
        option_axes=build_option_axes(axes))
    kwargs.update(over)
    return JointArchHwProblem(**kwargs)


class TestRungs:
    def test_a_wide_dimension_holds_at_most_the_cap_on_the_grid_with_both_ends(self):
        rungs = ladder_rungs(60, 1000, grid=CORE_DIM_GRANULARITY)
        assert len(rungs) <= MAX_RUNGS and len(rungs) >= MAX_RUNGS - 4
        assert rungs[0] == 64 and rungs[-1] == 1000
        assert all(r % CORE_DIM_GRANULARITY == 0 and 60 <= r <= 1000 for r in rungs)
        assert list(rungs) == sorted(set(rungs))

    def test_a_narrow_dimension_keeps_every_grid_line(self):
        assert ladder_rungs(64, 256, grid=8) == tuple(range(64, 257, 8))

    def test_a_count_ladder_spans_its_bounds(self):
        rungs = ladder_rungs(1, 500, grid=1)
        assert rungs[0] == 1 and rungs[-1] == 500 and len(rungs) <= MAX_RUNGS

    def test_bounds_without_a_grid_line_are_refused_by_name(self):
        with pytest.raises(ValueError, match="no multiple of 8"):
            ladder_rungs(65, 70, grid=8)


class TestTheSpaceFromADescription:
    def test_ladders_per_core_type_and_their_sizes(self):
        d = _description(num_core_types=2)
        space = typed_space_from_description(d, ["total_param_capacity"], run_fixed_values(d))
        names = [lad.name for lad in space.ladders]
        assert names == ["core0_max_axons", "core0_max_neurons", "core0_count",
                         "core1_max_axons", "core1_max_neurons", "core1_count"]
        assert all(len(lad.values) <= MAX_RUNGS for lad in space.ladders)
        assert space.ladder("core1_max_neurons").values[0] == 64
        assert space.ladder("core1_count").values[-1] == 500

    def test_every_card_is_stated(self):
        d = _description("joint", arch_options=[("mlp_width_1", [8, 16, 32]), ("base_activation", ["ReLU", "GELU"])])
        space = typed_space_from_description(d, ["total_param_capacity", "estimated_accuracy"], run_fixed_values(d),
                                             option_axes=build_option_axes(["encoding_layer_placement"]),
                                             model_type="simple_mlp")
        assert all(lad.card().strip() for lad in space.ladders)
        assert "max_axons" in space.ladder("core0_max_axons").card()
        assert "cores" in space.ladder("core0_count").card()
        assert "encoding_layer_placement" in space.ladder("encoding_layer_placement").card()
        assert all(o.description and o.unit for o in space.objectives)
        assert {o.name: o.goal for o in space.objectives} == {"total_param_capacity": "min",
                                                               "estimated_accuracy": "max"}
        spec = space.to_spec()
        assert spec["prose"] and spec["evaluation"]

    def test_the_fixed_values_are_the_runs(self):
        d = _description()
        fixed = run_fixed_values(d, fixed_model_config=_MODEL)
        assert fixed == {"weight_bits": 5, "target_tq": 4, "model_config": _MODEL}
        legacy = d.to_agent_evolve_schema()["platform_constraints"]["weight_bits"]
        assert legacy == "5 (fixed)"

    def test_a_searched_key_is_not_fixed(self):
        d = _description("joint", arch_options=[("mlp_width_1", [8, 16])])
        fixed = run_fixed_values(d, fixed_model_config=_MODEL, searched=["weight_bits"])
        assert fixed == {"target_tq": 4}


class TestTheCodec:
    def test_hardware_round_trip_and_the_fixed_model(self):
        d = _description()
        problem = _problem(d, axes={"encoding_layer_placement": None, "weight_bits": {"bounds": [2, 8]}})
        codec = LadderCodec.from_description(d, problem.option_axes)
        codec.check_against(problem)
        rng = random.Random(0)
        for _ in range(12):
            flat = {lo.name: rng.choice(lo.rungs) for lo in codec.loci}
            structured = codec.decode(problem, flat)
            core = structured["platform_constraints"]["cores"][0]
            assert (core["max_axons"], core["max_neurons"], core["count"]) == (
                flat["core0_max_axons"], flat["core0_max_neurons"], flat["core0_count"])
            assert structured["model_config"] == _MODEL
            assert structured["deployment_options"]["weight_bits"] == flat["weight_bits"]
            assert codec.encode(structured) == flat

    def test_joint_round_trip_with_model_options(self):
        d = _description("joint", arch_options=[("mlp_width_1", [8, 16, 32]), ("base_activation", ["ReLU", "GELU"])],
                         core_axons_bounds=[64, 256], core_neurons_bounds=[64, 256], core_count_bounds=[8, 64])
        problem = _problem(d)
        codec = LadderCodec.from_description(d)
        loci = codec.loci
        for combo in itertools.islice(itertools.product(*(lo.rungs for lo in loci)), 0, None, 997):
            flat = {lo.name: v for lo, v in zip(loci, combo)}
            structured = codec.decode(problem, flat)
            assert structured["model_config"]["mlp_width_1"] == flat["mlp_width_1"]
            assert codec.encode(structured) == flat

    def test_the_declared_platform_seeds_on_its_nearest_rungs(self):
        d = _description()
        problem = _problem(d)
        codec = LadderCodec.from_description(d)
        seed = declared_platform_seed(codec, problem)
        assert seed["core0_count"] == min(codec.loci[2].rungs, key=lambda r: abs(math.log(r / 40)))
        assert seed["core0_max_axons"] in codec.loci[0].rungs
        space = typed_space_from_description(d, ["total_param_capacity"], run_fixed_values(d), seeds=[seed])
        assert space.seeds == (seed,)

    def test_a_seed_is_skipped_when_the_declared_chip_has_another_core_type_count(self):
        d = _description(num_core_types=2)
        assert declared_platform_seed(LadderCodec.from_description(d), _problem(d)) is None

    def test_another_encoding_is_refused_by_name(self):
        d = _description()
        problem = _problem(d, axes=["encoding_layer_placement"])
        with pytest.raises(ValueError, match="another description"):
            LadderProblem(problem, LadderCodec.from_description(d))
