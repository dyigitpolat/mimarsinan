"""[merge] The per-layer mask ``multiplexed_layers`` (deploy-opt) beside the throughput branch's layer copies
(``layer_replication``) and batch pipeline (``batch_pipeline_slots``). Each was planned, built and certified without the
other, so a declaration of both is refused by name at the capability and at the one planner
(``refuse_layers_with_copies``). Either alone declares as on its own branch."""

from __future__ import annotations

import pytest

from mimarsinan.mapping.platform.mapping_structure import (
    BatchPipelineError, ChipCapabilities, PositionMultiplexingError, refuse_layers_with_copies)
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes

PIPE = {"allow_scheduling": True, "position_multiplexing": True, "pipelined_multiplexing": True}


def _caps(**declared):
    return ChipCapabilities.from_platform_constraints({"max_axons": 64, "max_neurons": 64, **PIPE, **declared})


class TestTheRule:
    def test_the_mask_with_layer_copies_refuses_by_name(self):
        with pytest.raises(PositionMultiplexingError, match="multiplexed_layers and layer_replication"):
            refuse_layers_with_copies([0, 1], True)

    def test_the_mask_with_the_batch_pipeline_refuses_by_name(self):
        with pytest.raises(BatchPipelineError, match="multiplexed_layers and batch_pipeline_slots"):
            refuse_layers_with_copies([0], None, 2)

    @pytest.mark.parametrize("layers,copies,slots", [
        (None, True, 2), (None, None, None), ([0], None, None), ([0], False, None), (None, False, None)])
    def test_either_alone_passes(self, layers, copies, slots):
        refuse_layers_with_copies(layers, copies, slots)


class TestTheCapability:
    def test_both_declared_refuse_where_the_key_enters(self):
        with pytest.raises(PositionMultiplexingError, match="multiplexed_layers and layer_replication"):
            _caps(multiplexed_layers=[0], layer_replication=True)

    def test_the_mask_with_copies_declared_false_is_the_mask_alone(self):
        caps = _caps(multiplexed_layers=[1, 0], layer_replication=False)
        assert caps.multiplexed_layers == (0, 1) and caps.layer_replication is False

    def test_copies_alone_declare_as_on_the_throughput_branch(self):
        caps = _caps(layer_replication=True, wavefront_group_cores=4)
        assert caps.multiplexed_layers is None and caps.layer_replication is True
        assert caps.wavefront_group_cores == 4


class TestThePlanner:
    def test_the_planner_refuses_both_before_planning(self):
        with pytest.raises(PositionMultiplexingError, match="multiplexed_layers and layer_replication"):
            plan_program_passes([], [], position_multiplexing=True, pipelined_multiplexing=True,
                                multiplexed_layers=[0], layer_replication=True)
