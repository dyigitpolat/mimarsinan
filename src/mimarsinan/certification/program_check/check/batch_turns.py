"""The order of a batch that a program states (``mapping/support/batch_order.py``), where a load of weights serves the
whole batch: every run of the batch executes the stages of one load before any run executes those of the next one.

The conditions of Theorem 1 are read on one run. A batch of several runs in this order gives every input that run's
outputs if (H10) a load is a run of consecutive passes and only its first stage writes weights or operand payloads, so
every input of the batch computes on the weights of its load and the next load starts after the last of them, and (H9)
no stage reads a value that a wavefront group holds in the on-chip buffer over the end of a load, where the values of
another run take its place. A value that crosses groups waits outside the chip, one place per input of the batch."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.mapping.ir.dynamic_bank import stage_payload_sources
from mimarsinan.mapping.support.batch_order import batch_load
from mimarsinan.mapping.support.wavefront_stages import input_slot, stage_groups


def check_batch_turns(program: Any, h9: ConditionResult, h10: ConditionResult) -> int:
    """H9's ``read_across_runs`` and H10's ``load_order`` and ``write_inside_load`` on a program that states loads;
    nothing on one that states none. Returns the loads."""
    stages = list(program.stages)
    neural = [(i, s) for i, s in enumerate(stages) if s.kind == "neural"]
    if all(batch_load(s) is None for _i, s in neural):
        return 0
    bindings = getattr(program, "dynamic_bank_bindings", None) or {}
    last: Optional[int] = None
    for _index, stage in neural:
        h10.checked += 1
        load, where = batch_load(stage), f"pass {stage.name}"
        writes = not getattr(stage, "schedule_weights_resident", False)
        starts = load is not None and load == (0 if last is None else last + 1)
        if load is None or not (starts or load == last):
            h10.add(Violation("H10", "load_order", where, f"states load {load} after load {last}: the passes of a load "
                              "follow one another, and the loads are numbered in their order"))
        elif starts and not writes:
            h10.add(Violation("H10", "load_order", where, f"starts load {load} without writing weights: the runs of the "
                              "batch would take turns inside the load it runs on"))
        if (writes or stage_payload_sources(stage, bindings)) and not starts:
            h10.add(Violation("H10", "write_inside_load", where, f"writes weights inside load {load}: the next run of "
                              "the batch still computes on the weights that it replaces"))
        last = last if load is None else load
    _buffered_reads(stages, neural, h9)
    return 0 if last is None else last + 1


def _buffered_reads(stages: List[Any], neural: List[Tuple[int, Any]], h9: ConditionResult) -> None:
    """No stage reads a value that its own group holds on the chip and that a stage of another load produced."""
    groups = stage_groups(stages)
    made: Dict[Tuple[Optional[int], int], int] = {}   # per input slot and node, the stage that produced it
    for index, stage in neural:
        slot = input_slot(stage)
        b = None if slot is None else int(slot.slot)
        h9.checked += 1
        late = sorted({int(s.node_id) for s in stage.input_map
                       if (p := made.get((b, int(s.node_id)), made.get((None, int(s.node_id))))) is not None
                       and groups[p] is not None and groups[p] == groups[index]
                       and batch_load(stages[p]) != batch_load(stage)})
        if late:
            h9.add(Violation("H9", "read_across_runs", f"stage {index} ({stage.name})", f"reads node(s) {late[:6]}, which "
                             "its own group keeps in the on-chip buffer, after the other runs of the batch: their "
                             "values take the same places"))
        for s in stage.output_map:
            made[(b, int(s.node_id))] = index
