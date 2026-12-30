"""The carried values of an overlap schedule (``overlap``): the intervals the estimate prices, each value's way out of
the buffer and into it, and the room the values take."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.mapping.support.overlap import OverlapSchedule
from mimarsinan.mapping.support.wavefront_stages import input_slot

Value = Tuple[int, int]  # an input slot and a node
Loads = Sequence[Sequence[int]]  # per load, the passes of each of its intervals


class Crossing(NamedTuple):
    """A value read by another load than its own: its size, where it is made, and per reading load the first and last
    interval that reads it (its own load's among them)."""

    values: int
    load: int
    interval: int
    reads: Dict[int, List[int]]


def check_values(stated: OverlapSchedule, stages: List[Any], place: List[Tuple[int, int]], loads: Loads,
                 h9: ConditionResult) -> List[Dict[int, List[int]]]:
    """H9's rules on ``stages`` (``place``: per stage its load and interval); returns, per load, the values that move into
    and out of the buffer by interval."""
    crossings, own = _values(stages, place)
    _stated_intervals(stated, loads, crossings, h9)
    moved = _transfers(stated, loads, crossings, h9)
    _buffer(stated, loads, crossings, own, h9)
    return moved


def _values(stages: List[Any], place: List[Tuple[int, int]]) -> Tuple[Dict[Value, Crossing], List[Tuple[int, int, int, int]]]:
    """The values that another load than their own reads, and ``(size, load, first, last)`` of those that only their own
    load reads."""
    made: Dict[Value, Tuple[int, int, Any]] = {}  # per value: its size, the stage that makes it, its segment
    reads: Dict[Value, Dict[int, List[int]]] = {}
    for index, stage in enumerate(stages):
        slot = input_slot(stage)
        b = 0 if slot is None else int(slot.slot)
        load, e = place[index]
        for node in {int(s.node_id) for s in stage.input_map}:
            if (b, node) in made and made[b, node][2] == stage.schedule_segment_index:
                held = reads.setdefault((b, node), {}).setdefault(load, [e, e])
                held[1] = max(held[1], e)
        for s in stage.output_map:
            value = (b, int(s.node_id))
            made[value] = (int(s.size) + (made[value][0] if value in made and made[value][1] == index else 0), index,
                           stage.schedule_segment_index)
    crossings, own = {}, []
    for value, by_load in reads.items():
        size, index, _segment = made[value]
        load, e = place[index]
        if set(by_load) - {load}:
            crossings[value] = Crossing(size, load, e, by_load)
        else:
            own.append((size, load, e, by_load[load][1]))
    return crossings, own


def _stated_intervals(stated: OverlapSchedule, loads: Loads, crossings: Dict[Value, Crossing],
                      h9: ConditionResult) -> None:
    """The intervals that the estimate prices are the program's: their passes and the bytes they first read and make."""
    want = [[[passes, 0, 0] for passes in load] for load in loads]
    if stated.budget.transfer_bytes is not None:
        for value in crossings.values():
            want[value.load][value.interval][2] += value.values
            for load, (first, _last) in value.reads.items():
                if load != value.load:
                    want[load][first][1] += value.values
        want = [[[p, *(stated.budget.value_size(v) if v else 0 for v in moved)] for p, *moved in load] for load in want]
    h9.checked += sum(map(len, want))
    if (got := [[list(i) for i in load] for load in stated.loads]) != want:
        where = next(((n, e) for n, load in enumerate(want) for e, i in enumerate(load)
                      if n >= len(got) or e >= len(got[n]) or got[n][e] != i), (len(want), 0))
        h9.add(Violation("H9", "overlap_estimate", "load %d interval %d" % where, "the schedule's passes, or the bytes it "
                         "states as first read and made, are not the program's: the estimate prices other intervals"))


def _transfers(stated: OverlapSchedule, loads: Loads, crossings: Dict[Value, Crossing], h9: ConditionResult
               ) -> List[Dict[int, List[int]]]:
    """Every value that crosses loads leaves once after it is made and enters once per reading load before it is read; per
    load, the values that move into and out of the buffer by interval (-1 and the count of intervals: in the neighbouring
    runs, or alone beside the load). A value leaves by the end of its own load and enters from the start of a later one on,
    so it never enters before it has left."""
    moved: List[Dict[int, List[int]]] = [{} for _ in loads]
    if stated.budget.transfer_bytes is None:
        return moved
    enters: Dict[Tuple[Value, int], List[int]] = {}
    leaves: Dict[Value, List[int]] = {}
    for t in stated.transfers:
        h9.checked += 1
        value = (t.slot, t.node)
        known = crossings.get(value)
        if known is None or not 0 <= t.load < len(loads) or t.values != known.values or (
                (t.load == known.load or t.load not in known.reads) if t.into else t.load != known.load):
            h9.add(Violation("H9", "unknown_transfer", f"load {t.load}", f"moves {t.values} values of node {t.node} (input "
                             f"slot {t.slot}), which no pass of the load makes or reads as stated"))
            continue
        moved[t.load].setdefault(t.interval, [0, 0])[0 if t.into else 1] += t.values
        if t.into:
            enters.setdefault((value, t.load), []).append(t.interval)
        else:
            leaves.setdefault(value, []).append(t.interval)
    for value, known in crossings.items():
        where = f"node {value[1]} of input slot {value[0]}"
        left, end = leaves.get(value, []), len(loads[known.load])
        if len(left) != 1 or not known.interval < left[0] <= end:
            h9.add(Violation("H9", "value_leaves_too_early", where, f"load {known.load} makes it in interval "
                             f"{known.interval} of {end}, and it leaves the buffer in interval(s) {left}: a value leaves once, "
                             "after the interval that makes it and before the next load starts"))
        for load, (first, _last) in known.reads.items():
            into = enters.get((value, load), [])
            if load != known.load and (load < known.load or len(into) != 1 or not -1 <= into[0] < first):
                h9.add(Violation("H9", "value_not_in_buffer", where, f"load {load} first reads it in interval {first}, load "
                                 f"{known.load} makes it, and it enters the buffer in interval(s) {into}: a value enters once, "
                                 "after the load that makes it has ended and before the interval that reads it starts"))
    return moved


def _buffer(stated: OverlapSchedule, loads: Loads, crossings: Dict[Value, Crossing],
            own: List[Tuple[int, int, int, int]], h9: ConditionResult) -> None:
    """The most values the buffer holds in an interval fit its declared bytes, the neighbouring runs' values included."""
    budget = stated.budget
    if budget.buffer_bytes is None or budget.transfer_bytes is None:
        return
    spans = [(load, first, last, size) for size, load, first, last in own]
    for t in stated.transfers:
        known = crossings.get((t.slot, t.node))
        if known is None or not 0 <= t.load < len(loads) or not -1 <= t.interval <= len(loads[t.load]):
            continue  # ``_transfers`` names it
        if t.into:
            spans.append((t.load, t.interval, known.reads.get(t.load, [t.interval] * 2)[1], known.values))
        else:
            spans.append((t.load, known.interval, max(t.interval, known.reads.get(t.load, [0, 0])[1]), known.values))
    for number, load in enumerate(loads):
        end = len(load)
        change = [0] * (end + 1)
        for at, first, last, size in spans:
            if at != number:
                continue
            for a, z in ((max(first, 0), min(last, end - 1)),) + (() if budget.runs < 2 else (
                    ((end + first, end - 1),) if first < 0 else ()) + (((0, last - end),) if last >= end else ())):
                if a <= z:
                    change[a] += size
                    change[z + 1] -= size
        held = 0
        for e in range(end):
            held += change[e]
            h9.checked += 1
            if budget.value_size(held) > budget.buffer_bytes:
                h9.add(Violation("H9", "buffer_exceeded", f"load {number} interval {e}", f"the buffer holds {held} values, "
                                 f"{budget.value_size(held)} bytes, and the chip declares {budget.buffer_bytes}"))
                break
