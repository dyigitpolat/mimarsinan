"""A batch on one chip in the order that its program states, writes and transfers beside the computation included.

``run_batch`` executes a value program whose loads each serve the whole batch (``mapping/support/batch_order.py``) with
one set of cores, one on-chip buffer that all runs share and one store. Where the program states an overlap schedule
(``mapping/support/overlap``), the cells take each write in its interval and each crossing value moves in its interval;
else a load is written before its first pass and values move between intervals. Every product finds its weights in the
cells of its core and every read finds its value in the buffer, or the run stops by name. Within an interval the writes
start first and the passes run in reverse order, so a product that depends on the order of an interval's work fails. The
arithmetic of a pass is the value executor's own. The run measures what it used: the most values in the buffer, the
values that moved, the bytes written beside the computation and alone, and the intervals that hold more than their
budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import (
    assemble_segment_input_torch, gather_final_output_torch, store_segment_output_torch)
from mimarsinan.chip_simulation.value_run.batch_chip import BatchRunError, Buffer, Cells, Key, layout_tiles
from mimarsinan.chip_simulation.value_run.host_ops import execute_host_op
from mimarsinan.chip_simulation.value_run.value_execution import ValueSegmentScope, run_neural_segment_values
from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC
from mimarsinan.mapping.support.barrier_intervals import barrier_interval
from mimarsinan.mapping.support.batch_order import batch_load, batch_turns
from mimarsinan.mapping.support.overlap import OverlapSchedule, Write, stated_overlap
from mimarsinan.mapping.support.period_census import SCHEDULE_RESIDENT_CORES
from mimarsinan.mapping.support.wavefront_stages import (
    SCHEDULE_CORE_ORDINALS, core_ordinals, dark_cores, input_slot, program_slots)

At = Tuple[int, int, int]
DTYPE = VALUE_ARITHMETIC.core_dtype  # the record's arithmetic of the value domain


@dataclass
class BatchRun:
    """What a batch used: runs, loads, passes and intervals per run, the most values in the buffer, the values that
    entered and left, the bytes written beside computation and alone, the intervals that took writes, and the intervals
    whose writes and transfers exceed the budget that the schedule assumes."""

    inputs: int
    runs: int
    loads: int = 0
    passes: int = 0
    intervals: int = 0
    peak_values: int = 0
    values_in: int = 0
    values_out: int = 0
    bytes_beside: int = 0
    bytes_alone: int = 0
    intervals_with_writes: int = 0
    intervals_over_budget: int = 0


class _Values:
    """Per stage its interval in its load; per value the loads that read it with their first and last interval, and the
    load and interval that make it. A value read by the host, by another segment or as an output waits outside."""

    def __init__(self, stages: List[Any]) -> None:
        self.place: Dict[int, Tuple[int, int]] = {}
        self.intervals: List[List[List[List[int]]]] = []  # per load and interval its passes, each its stages
        self.made: Dict[Tuple[int, int], Tuple[int, int, int]] = {}  # per slot and node: the stage, its size, its segment
        self.reads: Dict[Tuple[int, int], Dict[int, List[int]]] = {}
        last: Any = None
        for i, stage in enumerate(stages):
            if stage.kind != "neural":
                continue
            load = int(batch_load(stage) or 0)
            while len(self.intervals) <= load:
                self.intervals.append([])
            number = barrier_interval(stage)
            key = (load, stage.schedule_segment_index, ("pass", stage.schedule_pass_index) if number is None else number)
            if key != last:
                self.intervals[load].append([])
                last = key
            passes = self.intervals[load][-1]
            if not passes or stages[passes[-1][-1]].schedule_pass_index != stage.schedule_pass_index:
                passes.append([])
            passes[-1].append(i)
            e, b = len(self.intervals[load]) - 1, slot_of(stage)
            self.place[i] = (load, e)
            for s in stage.input_map:
                value = (b, int(s.node_id))
                if self.inside(value, stage):
                    held = self.reads.setdefault(value, {}).setdefault(load, [e, e])
                    held[1] = max(held[1], e)
            for s in stage.output_map:
                value = (b, int(s.node_id))
                size = self.made[value][1] if value in self.made else 0
                self.made[value] = (i, size + int(s.size), stage.schedule_segment_index)

    def inside(self, value: Tuple[int, int], stage: Any) -> bool:
        """Whether ``stage`` reads ``value`` from the buffer: a stage of its own segment made it."""
        return value in self.made and self.made[value][2] == stage.schedule_segment_index


def slot_of(stage: Any) -> int:
    slot = input_slot(stage)
    return 0 if slot is None else int(slot.slot)


def run_batch(program: Any, inputs: torch.Tensor) -> Tuple[torch.Tensor, BatchRun]:
    """The outputs of a batch of ``inputs`` (rows first) and what the chip used for it (module docstring)."""
    stages = program.stages
    slots = program_slots(stages) or 1
    flat = inputs.reshape(len(inputs), -1).to(DTYPE)
    stated = stated_overlap(program)
    if any(s.kind == "neural" and (batch_load(s) is None or getattr(s, "retimed_level_stages", None)) for s in stages):
        raise BatchRunError("run_batch executes a value program whose loads each serve the whole batch, and a stage states "
                            "no load")
    if len(flat) % slots or (stated is not None and len(flat) != stated.budget.runs * slots):
        raise BatchRunError(f"{len(flat)} inputs are no batch of this program: a run serves {slots}, and its schedule "
                            f"states {'any number of' if stated is None else stated.budget.runs} runs")
    out = BatchRun(len(flat), len(flat) // slots)
    outside: List[List[Dict[int, Any]]] = [[{-2: flat[r * slots + b:r * slots + b + 1]} for b in range(slots)]
                                           for r in range(out.runs)]
    with torch.no_grad():
        chip = _Chip(program, stated, outside, out)
        for turn in batch_turns(stages):
            stage = stages[turn[0]]
            if stage.kind == "neural":
                chip.load(int(batch_load(stage) or 0), turn)
                continue
            for states in outside:
                for state in states:
                    state[int(stage.compute_op.id)] = execute_host_op(stage.compute_op, state[-2], state,
                                                                      dtype=DTYPE, twins=chip.twins)
        width = len(program.output_sources.flatten())
        result = torch.zeros((len(flat), width), dtype=DTYPE)
        for r, states in enumerate(outside):
            for b, state in enumerate(states):
                row = slice(r * slots + b, r * slots + b + 1)
                result[row] = gather_final_output_torch(program.output_sources, state, flat[row], 1, flat.device,
                                                        DTYPE)
    buffer = chip.buffer
    out.peak_values, out.values_in, out.values_out = buffer.peak, buffer.into, buffer.out
    if buffer.ready:
        raise BatchRunError(f"{len(buffer.ready)} values stay in the buffer after the batch")
    return result, out


class _Chip:
    def __init__(self, program: Any, stated: Optional[OverlapSchedule], outside: Any, out: BatchRun) -> None:
        self.stages, self.stated, self.outside, self.out = program.stages, stated, outside, out
        self.values, self.cells, self.buffer = _Values(program.stages), Cells(), Buffer()
        self.scope, self.twins = ValueSegmentScope(plan_cache={}), {}  # type: ignore[var-annotated]
        self.tiles: Dict[int, Tuple[List[Any], List[int]]] = {}
        self.kept = 0  # the first core that no kept load holds
        self.writes: Dict[At, List[Write]] = {}
        self.moves = stated is not None and stated.budget.transfer_bytes is not None
        self.planned = stated is not None and bool(stated.cells)
        for w in stated.writes if stated is not None else ():
            self.writes.setdefault((w.at_load, w.run, w.interval), []).append(w)

    def layout(self, load: int) -> Tuple[List[Any], List[int]]:
        """The tiles of a load, read off its writing stage while the load or the one before it runs."""
        if load not in self.tiles:
            head = self.stages[self.values.intervals[load][0][0][0]]
            self.tiles[load] = layout_tiles(head.hard_core_mapping.cores)
        return self.tiles[load]

    def load(self, load: int, turn: Tuple[int, ...]) -> None:
        intervals = self.values.intervals[load]
        self.out.loads += 1
        self.out.passes += sum(map(len, intervals))
        self.out.intervals += len(intervals)
        self.scope.begin_chain(self.stages[turn[0]].hard_core_mapping)
        cells = self._written_alone(load, turn) if not self.planned else self.stated.cells[load]  # type: ignore[union-attr]
        into, away, freed = self._moves(load, len(intervals))
        end = self.out.runs * len(intervals)
        for key, size in into.pop(-1, ()):
            self.buffer.enter(key, size, at_once=True)
        for at in range(end):
            run, e = divmod(at, len(intervals))
            due = self.writes.get((load, run, e), ())
            for w in due:
                if not w.beside:  # alone before the interval, as an interval of their own
                    self._write(w)
            self.cells.settle()
            written = sum(self._write(w) for w in due if w.beside)
            for key, size in into.get(at, ()):
                self.buffer.enter(key, size, at_once=not self.moves)
            for key in away.get(at, ()) if self.moves else ():
                self.buffer.leave(key)
            made = [self._execute(i, run, load, cells) for passes in reversed(intervals[e]) for i in passes]
            for key, size, value in (v for values in made for v in values):
                self.buffer.make(key, size, value)
            if self.moves or self.planned:
                self._budget(len(intervals[e]), written, sum(s for _k, s in into.get(at, ())) if self.moves else 0,
                             sum(self.values.made[k[1:]][1] for k in away.get(at, ())) if self.moves else 0)
            self.cells.settle()
            self.buffer.settle(freed.get(at) if self.moves else None)
            if not self.moves:
                for key in away.get(at, ()):
                    self.buffer.leave(key)
                self.buffer.settle(freed.get(at))
        for key in away.get(end, ()):
            self.buffer.leave(key)
        self.buffer.settle(freed.get(end))
        self.tiles.pop(load, None)

    def _written_alone(self, load: int, turn: Tuple[int, ...]) -> Tuple[int, ...]:
        """A load written before its first pass, on the chip's first cores, or beside the kept loads where it stays."""
        tiles, _first = self.layout(load)
        stays = getattr(self.stages[turn[0]], SCHEDULE_RESIDENT_CORES, None) is not None
        cells = tuple(range(self.kept, self.kept + len(tiles)))
        self.kept += len(tiles) if stays else 0
        for tile, (core, weights) in enumerate(zip(cells, tiles)):
            self.cells.write(core, (load, tile), weights, 1, 1)
        self.cells.settle()
        return cells

    def _write(self, w: Write) -> int:
        weights = self.layout(w.load)[0][w.tile]
        total = -(-weights.size * self.stated.budget.weight_bits // 8)  # type: ignore[union-attr]
        self.cells.write(self.stated.cells[w.load][w.tile], (w.load, w.tile), weights, w.size,  # type: ignore[union-attr]
                         total)
        self.out.bytes_beside += w.size if w.beside else 0
        self.out.bytes_alone += 0 if w.beside else w.size
        return w.size

    def _budget(self, passes: int, written: int, into: int, away: int) -> None:
        budget = self.stated.budget  # type: ignore[union-attr]
        moved = sum(budget.value_size(v) for v in (into, away) if v)
        self.out.intervals_with_writes += written > 0
        if written > (budget.room(passes, moved) if budget.write_bytes is not None else 0):
            self.out.intervals_over_budget += 1

    def _moves(self, load: int, count: int) -> Tuple[Dict[int, List[Tuple[Key, int]]], Dict[int, List[Key]], Dict[int, List[Key]]]:
        """Over the intervals of all runs of ``load``: the values that enter, those that leave, and those that give up
        their room when the interval ends."""
        into: Dict[int, List[Tuple[Key, int]]] = {}
        away: Dict[int, List[Key]] = {}
        freed: Dict[int, List[Key]] = {}
        enters, leaves = {}, {}
        if self.moves:
            for t in self.stated.transfers:  # type: ignore[union-attr]
                if t.load == load:
                    (enters if t.into else leaves)[t.slot, t.node] = t.interval
        for value, (stage, size, _segment) in self.values.made.items():
            reads = self.values.reads.get(value, {})
            own, crosses = self.values.place[stage][0] == load, bool(set(reads) - {self.values.place[stage][0]})
            if not (own and reads) and load not in reads:
                continue
            for run in range(self.out.runs):
                key, base = (run, *value), run * count
                if not own:
                    first, last = reads[load]
                    into.setdefault(base + (enters.get(value, first) if self.moves else first), []).append((key, size))
                else:
                    e = self.values.place[stage][1]
                    last = reads[load][1] if load in reads else e
                    if crosses:
                        gone = leaves.get(value, count) if self.moves else e
                        away.setdefault(base + gone, []).append(key)
                        last = max(last, gone)
                freed.setdefault(base + last, []).append(key)
        return into, away, freed

    def _execute(self, index: int, run: int, load: int, cells: Any) -> List[Tuple[Key, int, Any]]:
        """One stage of ``run`` on the cells and the buffer; returns the values it makes for the buffer."""
        stage, b, where = self.stages[index], slot_of(self.stages[index]), f"stage {index} ({self.stages[index].name})"
        mapping, state = stage.hard_core_mapping, self.outside[run][b]
        tiles, first = self.layout(load)
        dark = dark_cores(stage)
        for i, head in enumerate(core_ordinals(stage, len(mapping.cores))):
            for tile in range(first[head], first[head + 1]) if i not in dark else ():
                self.cells.compute(cells[tile], (load, tile), tiles[tile], where)
        view = dict(state)
        for s in stage.input_map:
            node = int(s.node_id)
            if self.values.inside((b, node), stage):
                view[node] = self.buffer.read((run, b, node), where)
        out = run_neural_segment_values(
            mapping, assemble_segment_input_torch(stage.input_map, view, 1, torch.device("cpu"), DTYPE),
            resident_head=self.scope.head_hcm, scope=self.scope, ordinals=getattr(stage, SCHEDULE_CORE_ORDINALS, None))
        got: Dict[int, Any] = {}
        store_segment_output_torch(stage.output_map, got, out)
        state.update(got)
        return [((run, b, node), self.values.made[b, node][1], value) for node, value in got.items()
                if (b, node) in self.values.reads]
