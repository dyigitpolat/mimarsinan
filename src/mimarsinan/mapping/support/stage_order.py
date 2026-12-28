"""Dependency order of a program's stages (theorem box H9): one rule at planning time, at build time and at run time."""

from __future__ import annotations

from itertools import chain
from typing import Any, Collection, Mapping, Optional, Sequence, Set

import numpy as np

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.ir.dynamic_bank import stage_payload_sources
from mimarsinan.mapping.support.wavefront_stages import program_slots, serves_slot


class StageOrderError(ToolchainRefusal, AssertionError):
    """A stage reads a node no earlier stage produced: the program does not run in dependency order (H9)."""


def execution_neural_stages(stage) -> list:
    """The neural stages a backend EXECUTES for one program stage.

    [C3 fused] a re-timed fused stage carries per-depth-level stages — each is
    run through the backend's ordinary per-stage path (assemble → boundary
    chain → encode → run → decode → store, real node-id I/O) — otherwise the
    stage itself executes directly.
    """
    levels = getattr(stage, "retimed_level_stages", None)
    return list(levels) if levels else [stage]


def require_inputs_produced(stage, produced: Collection[int], input_slot: Optional[int] = None) -> None:
    """[theorem box H9] every node a stage reads is the raw input or an earlier stage's output (``produced``: their node
    ids, at run time the state buffer). [thru:w2] In a run of one input slot's rows (``input_slot``) the buffer holds
    only that slot's rows, so a read of a row no earlier stage of its input wrote is refused by name."""
    if stage.kind == "neural":
        reads = {int(s.node_id) for s in getattr(stage, "input_map", None) or ()}
    elif stage.kind == "compute" and getattr(getattr(stage, "compute_op", None), "input_sources", None) is not None:
        sources = stage.compute_op.input_sources
        flat = sources.flatten() if hasattr(sources, "flatten") else sources
        reads = {int(src.node_id) for src in flat if getattr(src, "node_id", None) is not None}
    else:
        return
    missing = sorted(n for n in reads if n >= 0 and n not in produced)
    if missing and input_slot is not None:
        raise StageOrderError(
            f"stage {getattr(stage, 'name', '?')!r} of input slot {int(input_slot)} reads the rows of node(s) "
            f"{missing[:8]} that no earlier stage of its input wrote; a stage of the batch pipeline reads only its "
            f"input slot's rows, written by an earlier pass")
    if missing:
        raise StageOrderError(
            f"stage {getattr(stage, 'name', '?')!r} reads node(s) {missing[:8]} that no earlier stage produced; a program "
            f"runs its stages in dependency order (a pass after every pass it reads)")


def require_program_order(stages: Sequence[Any], bindings: Optional[Mapping[int, Any]] = None) -> None:
    """The run-time rule on a built program, before it runs: per input slot, every executed stage reads what an earlier
    stage of the slot produces, and (N2, ``bindings``) its operand banks' payload writes come before it."""
    slots = program_slots(stages)
    for slot in [None] if slots is None else range(slots):
        produced: Set[int] = set()
        for stage in stages:
            if slot is not None and not serves_slot(stage, slot):
                continue
            if stage.kind != "neural":
                require_inputs_produced(stage, produced, slot)
                if stage.compute_op is not None:
                    produced.add(int(stage.compute_op.id))
                continue
            unwritten = [n for n in stage_payload_sources(stage, bindings or {}) if n not in produced]
            if unwritten:
                raise StageOrderError(f"stage {stage.name!r} reads the operand payload of node(s) {unwritten[:8]} that "
                                      "no earlier stage writes; a product runs after both of its operands")
            for unit in execution_neural_stages(stage):
                require_inputs_produced(unit, produced, slot)
                produced.update(int(s.node_id) for s in unit.output_map)


def require_pass_order(softcores: Sequence[Any], census: Any, passes: np.ndarray) -> None:
    """The same rule on a shape-only plan: no softcore reads one of a later pass. ``passes`` states per input slot
    (row) and softcore its pass, in program order; ``census`` the walk's core-to-core wires."""
    pairs = np.fromiter(chain.from_iterable(census.pair_wires), dtype=np.int64).reshape(-1, 2)
    produced, read = passes[:, pairs[:, 0]], passes[:, pairs[:, 1]]
    late = (produced > read) & (read >= 0)
    if late.any():
        slot, wire = (int(i) for i in np.argwhere(late)[0])
        producer, consumer = (int(i) for i in pairs[wire])
        raise StageOrderError(
            f"the plan runs softcore {softcores[consumer].name!r} in pass {int(passes[slot, consumer])} and "
            f"{softcores[producer].name!r}, which it reads, in pass {int(passes[slot, producer])} ({int(late.sum())} such "
            f"wire(s)); a program runs its stages in dependency order (a pass after every pass it reads)")


def planned_passes(plan: Any, softcores: Sequence[Any]) -> np.ndarray:
    """Per input slot (one row without the batch pipeline) and softcore, its pass in the program's order of ``plan``
    (``ProgramPassPlan``); -1 for a softcore the plan does not hold."""
    index = {id(spec): i for i, spec in enumerate(softcores)}
    slots = max((int(segment.slots or 1) for _, segment in plan.segments), default=1)
    out = np.full((slots, len(softcores)), -1, dtype=np.int64)
    ordinal = 0
    for _, segment in plan.segments:
        for k, chunk in enumerate(segment.pass_lists):
            members = np.array([index[id(spec)] for spec in chunk], dtype=np.int64)
            if segment.input_slots is None:
                out[:, members] = ordinal
            else:
                out[np.asarray(segment.input_slots[k], dtype=np.int64), members] = ordinal
            ordinal += 1
    return out


def records_order_operands(records: Mapping[int, Any], operands: Mapping[int, Collection[int]]) -> bool:
    """Whether one segment's layout records run every fused add's operand before the add's core.

    The layout walk predates the lane fusion, so its records order every read but a fused add's operand (``operands``:
    per core, the cores its operand rows read). ``records``: per core of the segment its record, whose ``segment_id``
    and ``latency_tag`` the pass planner cuts and orders by; an operand of another segment is a carried value."""
    def runs_before(first: Any, then: Any) -> bool:
        return (int(first.segment_id or 0) <= int(then.segment_id or 0)
                and int(first.latency_tag or 0) < int(then.latency_tag or 0))

    return all(runs_before(records[producer], records[core])
               for core, producers in operands.items() if core in records
               for producer in producers if producer in records)
