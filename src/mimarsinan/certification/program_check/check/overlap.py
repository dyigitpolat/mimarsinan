"""The overlap schedule that a program states (``mapping/support/overlap``): weight writes and transfers of carried values
beside the computation.

The conditions of Theorem 1 read each load as written before its first pass and each carried value as present when it is
read. A schedule keeps both for every input of the batch if, read on the batch's intervals in their order, (H10) each
tile is written in full on one core of its own, after the last product that the core computes with the weights it held
before and before the interval of the tile's first product, and (H9) each value that crosses loads leaves the buffer
after the interval that makes it and enters it before the first interval that reads it. The estimate holds if each
interval's writes and transfers fit beside its passes as the budget assumes, the stated intervals are the program's, and
the values in the buffer never exceed its bytes. Every quantity is read off the program's stages here, never off the
planner."""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

from mimarsinan.certification.program_check.check.overlap_values import check_values
from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.deployment_record.build.payload_sizes import core_payload_bytes, core_sign_rows
from mimarsinan.mapping.crossbar_utilization import CoreOccupancy
from mimarsinan.mapping.packing.residency_tiles import expand_to_tiles, tile_rows
from mimarsinan.mapping.support.barrier_intervals import barrier_interval
from mimarsinan.mapping.support.batch_order import batch_load
from mimarsinan.mapping.support.overlap.schedule import OverlapSchedule, stated_overlap
from mimarsinan.mapping.support.period_census import (
    SCHEDULE_RESIDENT_CORES, resident_core_indices, rotation_rewrites)
from mimarsinan.mapping.support.wavefront_stages import core_ordinals, dark_cores

class LoadFacts:
    """One load as its stages run it: the passes of each interval, the bytes of each tile and the intervals in which it
    computes, and the first tile of each layout core."""

    def __init__(self) -> None:
        self.kept = True  # every core it holds stays on the chip over the batches
        self.passes: List[Set[int]] = []
        self.sizes: List[int] = []
        self.first_tile: List[int] = []
        self.computes: Dict[int, List[int]] = {}
        self.last: Any = None


def check_overlap(program: Any, h9: ConditionResult, h10: ConditionResult) -> int:
    """H10's and H9's rules on a program that states an overlap schedule; nothing on any other. Returns its writes."""
    stated = stated_overlap(program)
    if stated is None:
        return 0
    stages = [s for s in program.stages if s.kind == "neural"]
    if any(batch_load(s) is None for s in stages):
        h10.add(Violation("H10", "overlap_without_loads", "program", "states an overlap schedule, and a pass states no "
                          "load: nothing says when a core is free"))
        return 0
    loads, place = _loads(stages, stated.budget.weight_bits)
    moved = check_values(stated, stages, place, [[len(passes) for passes in load.passes] for load in loads], h9)
    if _writes(stated, loads, h10):
        _budget(stated, loads, moved, h10)
    return len(stated.writes)


def _loads(stages: List[Any], bits: int) -> Tuple[List[LoadFacts], List[Tuple[int, int]]]:
    """The loads of the program, and per stage its load and its interval in it."""
    loads: List[LoadFacts] = []
    place = []
    for stage in stages:
        number = int(batch_load(stage) or 0)
        while len(loads) <= number:
            loads.append(LoadFacts())
        load, mapping = loads[number], stage.hard_core_mapping
        key = (stage.schedule_segment_index, barrier_interval(stage))
        if key != load.last or key[1] is None:
            load.passes.append(set())
            load.last = key
        e = len(load.passes) - 1
        load.passes[e].add(int(stage.schedule_pass_index or 0))
        if not getattr(stage, "schedule_weights_resident", False):
            for core in mapping.cores:
                load.first_tile.append(len(load.sizes))
                load.sizes.extend(_tile_bytes(core, bits))
            load.first_tile.append(len(load.sizes))
            load.kept = load.kept and getattr(stage, SCHEDULE_RESIDENT_CORES, None) is not None and len(
                resident_core_indices(stage, len(mapping.cores))) == len(mapping.cores)
        dark, ordinals = dark_cores(stage), core_ordinals(stage, len(mapping.cores))
        for i in range(len(mapping.cores)):
            if i not in dark and ordinals[i] + 1 < len(load.first_tile):
                for tile in range(load.first_tile[ordinals[i]], load.first_tile[ordinals[i] + 1]):
                    held = load.computes.setdefault(tile, [e, e])
                    held[1] = e
        place.append((number, e))
    return loads, place


def _tile_bytes(core: Any, bits: int) -> List[int]:
    used = CoreOccupancy.from_hard_core(core)
    tiles = tuple((int(a), used.neurons_physical) for a in getattr(core, "fused_component_axons", None) or ()) or (
        (used.axons_physical, used.neurons_physical),)
    cells = expand_to_tiles([(used.cells_used, (used.axons_used, used.neurons_used), tiles)], ())[0]
    return [core_payload_bytes(c, bits, r) for c, r in zip(cells, tile_rows(core_sign_rows(core, used), tiles))]


def _writes(stated: OverlapSchedule, loads: List[LoadFacts], h10: ConditionResult) -> bool:
    """Every tile is written whole on a core of its own, after the core's last product with its earlier weights and before
    the interval of the tile's first product. Returns whether each write names a tile and an interval of the program."""
    if stated.budget.write_bytes is None or not rotation_rewrites(sum(not load.kept for load in loads)):
        if stated.writes:
            h10.add(Violation("H10", "write_place", "program", "states writes, and its budget has none beside a pass or "
                              "every load stays on the chip"))
        return False
    cells, runs = stated.cells, stated.budget.runs
    if [len(c) for c in cells] != [len(load.sizes) for load in loads] or any(
            len(set(c)) != len(c) or not all(0 <= core < stated.budget.cores for core in c) for c in cells):
        h10.add(Violation("H10", "one_core_per_tile", "program", "the schedule does not state one core of the chip for each "
                          "tile of a load, or gives two tiles of a load one core"))
        return False
    start = [0]
    for load in loads:
        start.append(start[-1] + runs * len(load.passes))
    span: Dict[Tuple[int, int], Tuple[int, int]] = {}  # per tile of a load, its first and last interval of the batch
    users: Dict[int, List[Tuple[int, int]]] = {}  # per core, the loads that compute on it and their last interval
    for number, load in enumerate(loads):
        for tile, (first, last) in load.computes.items():
            span[number, tile] = (start[number] + first, start[number] + (runs - 1) * len(load.passes) + last)
            users.setdefault(cells[number][tile], []).append((number, tile))
    done: Dict[Tuple[int, int], int] = {}
    valid = True
    for w in stated.writes:
        h10.checked += 1
        where = f"load {w.load} tile {w.tile}"
        if not (0 <= w.load < len(loads) and 0 <= w.tile < len(cells[w.load]) and 0 <= w.at_load < len(loads)
                and 0 <= w.run < runs and 0 <= w.interval < len(loads[w.at_load].passes) and w.size > 0):
            h10.add(Violation("H10", "write_place", where, "a write names a tile, a run or an interval that the batch does "
                              "not hold"))
            valid = False
            continue
        done[w.load, w.tile] = done.get((w.load, w.tile), 0) + w.size
        at = start[w.at_load] + w.run * len(loads[w.at_load].passes) + w.interval
        core = cells[w.load][w.tile]
        before = max((span[u][1] for u in users.get(core, ()) if u[0] < w.load), default=-1)
        first = span.get((w.load, w.tile), (None, None))[0]
        when = f"interval {w.interval} of run {w.run} of load {w.at_load}"
        if at <= before:
            h10.add(Violation("H10", "write_on_a_computing_core", where, f"core {core} is written in {when}, and it computes "
                              f"with the weights it holds in that interval or a later one"))
        if first is not None and (at > first or (w.beside and at == first)):
            h10.add(Violation("H10", "read_during_write", where, f"core {core} is written in {when}, and its first product "
                              "with these weights runs before that interval has ended"))
    for number, load in enumerate(loads):
        short = [t for t, size in enumerate(load.sizes) if done.get((number, t), 0) != size]
        if short:
            h10.add(Violation("H10", "write_incomplete", f"load {number}", f"tiles {short[:6]} are not written once in "
                              "full: a product would read the weights of an earlier load"))
    return valid


def _budget(stated: OverlapSchedule, loads: List[LoadFacts], moved: List[Dict[int, List[int]]], h10: ConditionResult
            ) -> None:
    """What is written beside an interval fits beside its passes and the values that move there."""
    beside: Dict[Tuple[int, int, int], int] = {}
    for w in stated.writes:
        if w.beside:
            key = (w.at_load, w.run, w.interval)
            beside[key] = beside.get(key, 0) + w.size
    budget = stated.budget

    def size(number: int, interval: int, way: int) -> int:
        values = moved[number].get(interval, (0, 0))[way]
        return budget.value_size(values) if values else 0

    for (number, run, e), written in beside.items():
        h10.checked += 1
        end = len(loads[number].passes)
        bytes_moved = size(number, e, 0) + size(number, e, 1)
        if e == end - 1 and run + 1 < budget.runs:
            bytes_moved += size(number, -1, 0)
        if e == 0 and run:
            bytes_moved += size(number, end, 1)
        room = budget.room(len(loads[number].passes[e]), bytes_moved)
        if written > room:
            h10.add(Violation("H10", "write_over_budget", f"load {number} run {run} interval {e}", f"{written} bytes are "
                              f"written beside {len(loads[number].passes[e])} passes and {bytes_moved} moved bytes, and "
                              f"{room} fit there: the interval lasts longer than the estimate states"))
