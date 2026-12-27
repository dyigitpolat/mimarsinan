"""The rule that cuts a kernel no pass of the chip holds, and the doors of its declaration."""

from __future__ import annotations

import inspect

import pytest

from mimarsinan.config_schema.defaults import DEFAULT_PLATFORM_CONSTRAINTS
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.validation import validate_deployment_config
from mimarsinan.mapping.layout.layout_ir_mapping import LayoutIRMapping
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities
from mimarsinan.mapping.support.plan_declarations import WideLayerSplitError
from mimarsinan.mapping.support.wide_layers import WideLayerSplit
from mimarsinan.mapping.verification.layout_verification_scheduling import compute_mapping_stats

KEY = "split_wide_layers"


def _platform(count=48, axons=128, neurons=256, **extra):
    base = {"cores": [{"max_axons": axons, "max_neurons": neurons, "count": count, "has_bias": False}],
            "allow_scheduling": True, "allow_coalescing": True, "allow_neuron_splitting": True, KEY: True}
    return {**base, **extra}


class TestTheRule:
    def test_a_kernel_above_the_chip_is_cut_at_a_cores_outputs(self):
        """ResNet-18's last convolutions on NeuRRAM: 4,609 rows take 37 cores and 512 outputs two columns of them."""
        assert WideLayerSplit.of(_platform()).parts(4609, 512) == ((0, 256), (256, 512))

    @pytest.mark.parametrize("rows, outputs", [(4609, 256), (2305, 512), (3072, 512), (65, 512)])
    def test_a_kernel_one_pass_holds_stays_whole(self, rows, outputs):
        assert WideLayerSplit.of(_platform()).parts(rows, outputs) == ((0, outputs),)

    def test_one_core_fewer_than_the_kernel_needs_cuts_it(self):
        assert len(WideLayerSplit.of(_platform(count=74)).parts(4609, 512)) == 1
        assert len(WideLayerSplit.of(_platform(count=73)).parts(4609, 512)) == 2

    def test_a_fan_in_above_the_chip_stays_whole_and_is_refused_as_before(self):
        """9,217 rows take 73 cores for one output: no cut along the outputs helps."""
        assert WideLayerSplit.of(_platform()).parts(9217, 1024) == ((0, 1024),)

    def test_the_last_part_holds_the_remainder(self):
        assert WideLayerSplit.of(_platform()).parts(4609, 600) == ((0, 256), (256, 512), (512, 600))

    def test_without_neuron_splitting_a_kernel_wider_than_a_core_is_cut(self):
        assert WideLayerSplit.of(_platform(allow_neuron_splitting=False)).parts(100, 512) == ((0, 256), (256, 512))

    def test_a_chip_that_fuses_adds_counts_the_operand_rows(self):
        """144 cores of 256 x 64 hold 4,608 rows x 512 outputs, and not the 512 operand rows of a fused add beside
        them (COMPASS's chip S)."""
        chip = dict(count=144, axons=256, neurons=64)
        lanes = {"onchip_arithmetic": {"classes": ["L", "E"]}, "readout_law": {"adc_bits": 32}}
        cores = [{"max_axons": 256, "max_neurons": 64, "count": 144, "has_bias": True}]
        assert len(WideLayerSplit.of(_platform(**chip, cores=cores)).parts(4608, 512)) == 1
        split = WideLayerSplit.of({**_platform(**chip, cores=cores), **lanes})
        assert split.fused_adds and split.parts(4608, 512) == tuple((s, s + 64) for s in range(0, 512, 64))

    def test_a_per_axon_chip_counts_two_rows_per_input(self):
        cores = [{"max_axons": 64, "max_neurons": 16, "count": 4, "has_bias": True}]
        both = [WideLayerSplit.of(_platform(cores=[{**cores[0], **sign}]))
                for sign in ({}, {"weight_sign_granularity": "per_axon"})]
        assert [len(split.parts(128, 32)) for split in both] == [1, 2]

    def test_the_widest_core_type_sets_the_part_and_the_whole_pool_the_verdict(self):
        cores = [{"max_axons": 128, "max_neurons": 64, "count": 4, "has_bias": True},
                 {"max_axons": 128, "max_neurons": 32, "count": 8, "has_bias": True}]
        split = WideLayerSplit.of(_platform(cores=cores))
        assert split.width == 64 and split.parts(128, 256) == ((0, 256),)
        assert split.parts(256, 640)[0] == (0, 64)


class TestTheDeclaration:
    def test_it_is_a_cost_only_yes_or_no_of_the_mapping_strategy(self):
        entry = REGISTRY[KEY]
        assert str(entry.decision_class) == COST_ONLY and entry.type == "bool"
        assert (entry.section, entry.group, entry.passthrough) == ("platform_constraints", "mapping_strategy", True)
        assert KEY not in DEFAULT_PLATFORM_CONSTRAINTS

    @pytest.mark.parametrize("value", [None, False])
    def test_undeclared_or_false_nothing_is_cut(self, value):
        assert WideLayerSplit.of({**_platform(), KEY: value}) is None
        assert LayoutIRMapping(max_axons=8, max_neurons=8).wide_layers is None

    def test_the_capability_carries_it_and_the_planner_never_hears_it(self):
        """The planner takes the walk's cores, so its functions have no such keyword."""
        caps = ChipCapabilities.from_platform_constraints(_platform())
        assert caps.split_wide_layers is True and caps.capability_bits()[KEY] is True
        assert KEY not in caps.layout_kwargs() and KEY not in inspect.signature(compute_mapping_stats).parameters
        assert KEY not in ChipCapabilities.from_platform_constraints({"allow_scheduling": True}).capability_bits()

    def test_it_needs_a_chip_that_runs_several_passes(self):
        for door in (ChipCapabilities.from_platform_constraints, WideLayerSplit.of):
            with pytest.raises(WideLayerSplitError, match="needs allow_scheduling"):
                door(_platform(allow_scheduling=False))

    def test_a_value_that_is_no_yes_or_no_refuses_by_name(self):
        for door in (ChipCapabilities.from_platform_constraints, WideLayerSplit.of):
            with pytest.raises(WideLayerSplitError, match="must be a bool"):
                door({**_platform(), KEY: 2})

    def test_a_layer_to_type_rule_beside_it_refuses_by_name(self):
        with pytest.raises(WideLayerSplitError, match="layer_core_types"):
            WideLayerSplit.of(_platform(layer_core_types=[{"layers": ["*"], "weight_bits": 4}]))
        assert REGISTRY[KEY].legal_values({"layer_core_types": []}) == (False,)

    def test_the_document_door_names_a_wrong_value(self):
        errors = validate_deployment_config({"platform_constraints": {KEY: "wide"}})
        assert any(KEY in e for e in errors), errors
