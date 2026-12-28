"""A slotted program the executors cannot run as stated is refused by name: the recorded faults of the slot rule (an
output stage that states slot B, a slot count that is not the run's) and an output no stage of its slot produced."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import gather_final_output_numpy
from mimarsinan.chip_simulation.hybrid_run.hybrid_stage_runner import StageOrderError
from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.ir import IRSource
from mimarsinan.mapping.platform.mapping_structure import PositionMultiplexingError
from mimarsinan.mapping.support.wavefront_stages import SCHEDULE_INPUT_SLOT, InputSlot, input_slot

from unit.chip_simulation.value_run.integer_programs import integer_inputs

from . import vehicles as V

B = 3


@pytest.fixture(scope="module")
def block():
    return V.lane_program("block")


@pytest.fixture(scope="module")
def slotted(block):
    return V.build(block.ir, V.cores(8), True, batch_pipeline_slots=B, carry_input_slots=B)


def _stages_of(program, slot: int) -> list:
    return [i for i, s in enumerate(program.stages) if s.kind == "neural" and input_slot(s).slot == slot]


def _relabelled(program, index: int, slot: InputSlot):
    bad = copy.deepcopy(program)
    setattr(bad.stages[index], SCHEDULE_INPUT_SLOT, slot)
    return bad


EXECUTORS = {"value": V.value, "golden": run_golden}


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("fault", ["output_stage_states_slot_B", "slot_count_is_not_the_run_s"])
def test_a_slot_that_no_run_executes_as_stated_is_refused(block, slotted, executor, fault):
    if fault == "output_stage_states_slot_B":
        bad = _relabelled(slotted, _stages_of(slotted, B - 1)[-1], InputSlot(B, B))
    else:
        bad = _relabelled(slotted, _stages_of(slotted, 0)[0], InputSlot(0, B + 1))
    with pytest.raises(PositionMultiplexingError, match="batch_pipeline_slots: stage") as raised:
        EXECUTORS[executor](bad, integer_inputs(block, batch=B + 1))
    assert isinstance(raised.value, ToolchainRefusal)


def test_a_slot_whose_output_stage_is_missing_is_refused_by_name(block, slotted):
    bad = copy.deepcopy(slotted)
    del bad.stages[_stages_of(slotted, B - 1)[-1]]
    with pytest.raises(StageOrderError, match="no stage of this run produced"):
        V.value(bad, integer_inputs(block, batch=B + 1))


def test_the_numpy_gather_refuses_an_unproduced_output_by_name():
    sources = np.array([IRSource(node_id=4, index=0)])
    with pytest.raises(StageOrderError, match=r"output 0 reads node 4"):
        gather_final_output_numpy(sources, {}, np.zeros((1, 2)), 1, dtype=np.float64)
