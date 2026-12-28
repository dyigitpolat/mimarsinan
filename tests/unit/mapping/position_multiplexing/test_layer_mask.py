"""Position multiplexing's per-layer mask (``multiplexed_layers``): a declared cost-only mapping decision. Only the listed
layers' banks share one copy; every other bank keeps a copy per position. The masked program's outputs equal the
replicated program's and the identity program's at atol 0, and the two planes plan the same passes."""

from __future__ import annotations

import inspect

import pytest
import torch

from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.deployment_record.build.program_census import candidate_programming_census
from mimarsinan.mapping.layout.layout_plan import build_layout_plan
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType, LayoutSoftCoreSpec
from mimarsinan.mapping.noc import collect_noc_fragments
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities, PositionMultiplexingError
from mimarsinan.mapping.support.position_multiplexing import layer_shares
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes
from mimarsinan.mapping.verification.layout_verification_scheduling import compute_mapping_stats
from mimarsinan.mapping.verification.verifier import verify_hardware_config

from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs

from . import vehicles as V

VALUE_CORES = [{"max_axons": 160, "max_neurons": 32, "count": 64, "has_bias": True}]
CORES = [LayoutHardCoreType(32, 32, 16)]


def _bank(bank, n, perceptron, segment=0):
    return [LayoutSoftCoreSpec(10, 6, latency_tag=0, segment_id=segment, bank_id=bank, perceptron_index=perceptron,
                               name=f"b{bank}p{i}") for i in range(n)]


def _value(hybrid, x):
    with torch.no_grad():
        return ValueHybridCoreFlow(hybrid, dtype=torch.float64, device="cpu")(x.double())


@pytest.fixture(scope="module")
def resnet():
    return V.integer_resnet()


def _layers(ir):
    return sorted({int(c.perceptron_index) for c in ir.get_neural_cores()
                   if c.weight_bank_id is not None and c.perceptron_index is not None})


class TestTheDeclaration:
    def test_it_is_a_cost_only_list_of_the_mapping_strategy_relevant_under_multiplexing(self):
        entry = REGISTRY["multiplexed_layers"]
        assert str(entry.decision_class) == COST_ONLY
        assert (entry.section, entry.group, entry.passthrough) == ("platform_constraints", "mapping_strategy", True)
        assert entry.type == "int_list"

    def test_it_has_no_default(self):
        from mimarsinan.config_schema.defaults import DEFAULT_PLATFORM_CONSTRAINTS

        assert "multiplexed_layers" not in DEFAULT_PLATFORM_CONSTRAINTS

    def test_undeclared_it_is_absent_from_every_served_dict(self):
        caps = ChipCapabilities.from_platform_constraints({"allow_scheduling": True, "position_multiplexing": True})
        assert caps.multiplexed_layers is None and "multiplexed_layers" not in caps.layout_kwargs()

    def test_declared_it_is_read_sorted_and_forwarded(self):
        caps = ChipCapabilities.from_platform_constraints(
            {"allow_scheduling": True, "position_multiplexing": True, "multiplexed_layers": [3, 0, 2]})
        assert caps.multiplexed_layers == (0, 2, 3)
        assert caps.layout_kwargs()["multiplexed_layers"] == (0, 2, 3)

    @pytest.mark.parametrize("multiplexing", [None, False])
    def test_it_needs_position_multiplexing(self, multiplexing):
        with pytest.raises(PositionMultiplexingError, match="needs position_multiplexing"):
            ChipCapabilities(allow_scheduling=True, position_multiplexing=multiplexing, multiplexed_layers=(0,))

    @pytest.mark.parametrize("value", [[-1], [True], [1.0], "0,1", {"0": 1}, [1, 1], 3])
    def test_a_malformed_list_is_refused_by_name(self, value):
        with pytest.raises(PositionMultiplexingError, match="multiplexed_layers"):
            ChipCapabilities(allow_scheduling=True, position_multiplexing=True, multiplexed_layers=value)


def test_every_layout_helper_takes_it():
    keys = set(ChipCapabilities(allow_scheduling=True, position_multiplexing=True,
                                multiplexed_layers=(0,)).layout_kwargs())
    for helper in (compute_mapping_stats, verify_hardware_config, build_layout_plan, collect_noc_fragments):
        assert keys <= set(inspect.signature(helper).parameters), helper.__name__


class TestTheComposition:
    def test_an_instance_shares_only_when_its_layer_is_listed(self):
        specs = _bank(0, 2, perceptron=4) + _bank(1, 2, perceptron=5)
        assert layer_shares(specs, None) is None
        assert layer_shares(specs, (5,)) == [False, False, True, True]
        assert layer_shares(specs, (4, 5), [True, False, True, True]) == [True, False, True, True]

    def test_listed_banks_share_one_copy_and_the_others_keep_theirs(self):
        specs = _bank(0, 4, perceptron=0) + _bank(1, 4, perceptron=1)
        plan = plan_program_passes(specs, CORES, max_schedule_passes=64, position_multiplexing=True,
                                   multiplexed_layers=(1,))
        heads = [(tuple(s.bank_id for s in chunk), head) for (_, seg) in plan.segments
                 for chunk, head in zip(seg.pass_lists, seg.run_heads)]
        written = [bank for banks, head in heads if head for bank in banks]
        assert written.count(0) == 4 and written.count(1) == 1

    def test_every_layer_listed_is_the_undeclared_mask_byte_for_byte(self):
        specs = _bank(0, 4, perceptron=0) + _bank(1, 3, perceptron=1)
        full = plan_program_passes(specs, CORES, max_schedule_passes=64, position_multiplexing=True)
        assert plan_program_passes(specs, CORES, max_schedule_passes=64, position_multiplexing=True,
                                   multiplexed_layers=(0, 1)) == full

    def test_no_layer_listed_is_the_replicated_planner_byte_for_byte(self):
        specs = _bank(0, 4, perceptron=0) + _bank(1, 3, perceptron=1)
        replicated = plan_program_passes(specs, CORES, max_schedule_passes=64)
        assert plan_program_passes(specs, CORES, max_schedule_passes=64, position_multiplexing=True,
                                   multiplexed_layers=()) == replicated


@pytest.fixture(scope="module")
def programs(resnet):
    """Every other bank-backed layer listed, beside the key's two settings."""
    layers = _layers(resnet.ir)
    assert len(layers) >= 3
    half = tuple(layers[::2])
    built = {name: V.build(resnet.ir, VALUE_CORES, m, **kw) for name, m, kw in (
        ("replicated", False, {}), ("all", True, {}), ("half", True, {"multiplexed_layers": half}))}
    return half, built


class TestTheMaskedProgram:
    def test_outputs_equal_the_replicated_and_identity_programs_at_atol_0(self, resnet, programs):
        _, built = programs
        x = integer_inputs(resnet, 16)
        want = _value(resnet.identity().hybrid_mapping, x)
        assert len(V.neural(built["half"])) > len(V.neural(built["replicated"]))
        for name in ("replicated", "half", "all"):
            assert_exact(_value(built[name], x), want)
        identity = build_identity_hybrid_mapping(ir_graph=resnet.ir)
        assert_exact(_value(identity, x), want)

    def test_the_mask_moves_passes_and_written_bytes_between_the_two_settings(self, resnet, programs):
        half, built = programs
        passes = {name: len(V.neural(h)) for name, h in built.items()}
        assert passes["replicated"] < passes["half"] < passes["all"]
        bytes_ = {name: candidate_programming_census(
            V.fragments(resnet.ir, VALUE_CORES, name != "replicated",
                        **({"multiplexed_layers": half} if name == "half" else {})), weight_bits=8).reprogrammed_bytes
            for name in built}
        assert bytes_["all"] < bytes_["half"] < bytes_["replicated"]

    def test_both_planes_plan_the_same_passes_and_residency(self, resnet, programs):
        half, built = programs
        frag = V.fragments(resnet.ir, VALUE_CORES, True, multiplexed_layers=half)
        assert V.built_banks(built["half"], resnet.ir) == V.planned_banks(frag, list(resnet.ir.layout_softcores))
        assert [s.schedule_weights_resident for s in V.neural(built["half"])] == [
            p.resident for p in frag.pass_programs]
