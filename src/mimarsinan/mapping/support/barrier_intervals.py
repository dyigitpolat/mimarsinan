"""Shared barriers (declared ``products_per_barrier``): up to D products per core run between two barriers.

A barrier interval is a run of consecutive passes of one segment with no barrier between them: no pass of it reads a
value that a pass of it produces, and none but its first writes weights. So every read crosses a barrier, and inside an
interval each core computes its products one after another. A plan states per pass the number of its interval in its
segment (from 0, in pass order); a plan without the declaration states none and has a barrier between any two passes.
"""

from __future__ import annotations

from dataclasses import replace
from heapq import heapify, heappop, heappush
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from mimarsinan.mapping.support.plan_declarations import (
    PRODUCTS_PER_BARRIER as PRODUCTS_PER_BARRIER, BatchPipelineError, PositionMultiplexingError)
from mimarsinan.mapping.support.wavefront_rules import Entry, slot_turns

#: The stage attribute of a built program: the number of the stage's barrier interval in its segment.
SCHEDULE_BARRIER_INTERVAL = "schedule_barrier_interval"


def interval_wavefront(members: Sequence[int], keys: Sequence[Any], producers: Sequence[frozenset], start: int,
                       coalescing: Optional[Sequence[Optional[int]]], label: str, copies: Optional[Mapping[Any, int]],
                       inputs: int, products: int) -> Tuple[Dict[Entry, int], Dict[Entry, int], List[int]]:
    """A wavefront group with up to ``products`` products per core and interval: per entry (input slot, member) its
    pass and its copy, and per pass its interval (from 0). An instance runs in the first interval after its own input's
    producers in which its key's copies have a product left, in the earliest pass of that interval in which a copy is
    free; the members of a coalescing group share one pass."""
    group = set(members)
    units: Dict[object, List[int]] = {}
    for i in members:
        gid = None if coalescing is None else coalescing[i]
        units.setdefault(("own", i) if gid is None else gid, []).append(i)
    width = {keys[i]: 1 if copies is None else int(copies[keys[i]]) for i in members}
    free: Dict[Any, List[int]] = {key: [0] * (n * int(products)) for key, n in width.items()}
    for turns in free.values():
        heapify(turns)
    running: Dict[Tuple[Any, int], List[int]] = {}   # per key and interval, the instances of each of its passes
    placed: Dict[Entry, Tuple[int, int, int]] = {}   # per entry: its interval, its pass in it, its copy
    lengths: List[int] = []
    for b in range(int(inputs)):
        for unit in units.values():
            reads = [p for i in unit for p in producers[i] if p in group]
            if any((b, p) not in placed for p in reads):
                late = next(p for p in reads if (b, p) not in placed)
                raise PositionMultiplexingError(f"pipelined_multiplexing: in {label}, spec {late} is read before it is "
                                                "composed; pass transparency needs every read from an earlier pass")
            need: Dict[Any, int] = {}
            for i in unit:
                need[keys[i]] = need.get(keys[i], 0) + 1
            if (over := next((k for k, n in need.items() if n > width[k]), None)) is not None:
                raise PositionMultiplexingError(f"{PRODUCTS_PER_BARRIER}: in {label}, a coalescing group runs "
                                                f"{need[over]} instances of one bank together on {width[over]} copies")
            e = max([placed[(b, p)][0] + 1 for p in reads] + [heappop(free[keys[i]]) for i in unit])
            while (turn := _shared_turn(running, need, width, e, int(products))) is None:
                e += 1
            for i in unit:
                counts = running.setdefault((keys[i], e), [0] * int(products))
                placed[(b, i)] = (e, turn, counts[turn])
                counts[turn] += 1
                heappush(free[keys[i]], e + 1)
            lengths.extend([0] * (e + 1 - len(lengths)))
            lengths[e] = max(lengths[e], turn + 1)
    first = [int(start)]
    for length in lengths:
        first.append(first[-1] + length)
    return ({entry: first[e] + turn for entry, (e, turn, _c) in placed.items()},
            {entry: c for entry, (_e, _turn, c) in placed.items()},
            [e for e, length in enumerate(lengths) for _ in range(length)])


def _shared_turn(running, need, width, interval: int, products: int) -> Optional[int]:
    """The first pass of ``interval`` in which every key of ``need`` has the copies it needs free, None without one."""
    counts = [(running.get((key, interval)), width[key] - n) for key, n in need.items()]
    return next((t for t in range(products) if all(c is None or c[t] <= room for c, room in counts)), None)


def pass_intervals(entries: Sequence[Sequence[Entry]], heads: Sequence[bool], producers: Sequence[Iterable[int]],
                   products: int, first: int = 0) -> List[int]:
    """Per pass of passes already composed (``entries``: its (input slot, spec) instances; ``heads``: whether it writes
    weights) its interval, from ``first``: a pass joins the interval before it unless it writes, the interval is full,
    or it reads a value of it."""
    out: List[int] = []
    held: Set[Entry] = set()
    length = 0
    for chunk, head in zip(entries, heads):
        joins = out and not head and length < products and not any(
            (b, p) in held for b, i in chunk for p in producers[i])
        if not joins:
            held, length = set(), 0
        out.append(first if not out else out[-1] + (0 if joins else 1))
        held.update(chunk)
        length += 1
    return out


def plan_intervals(plan: Any, specs: Sequence[Any], producers: Optional[Sequence[Iterable[int]]],
                   products: Optional[int]) -> Any:
    """A segment planned outside every wavefront group (``SegmentPassPlan``) with the intervals its passes share."""
    if products is None:
        return plan
    if producers is None:
        raise PositionMultiplexingError(f"{PRODUCTS_PER_BARRIER}: this plan was given no producers, so no two of its "
                                        "passes are known to be independent")
    index = {id(spec): i for i, spec in enumerate(specs)}
    slots = plan.input_slots or tuple((0,) * len(chunk) for chunk in plan.pass_lists)
    entries = [[(int(b), index[id(spec)]) for b, spec in zip(own, chunk)] for own, chunk in zip(slots, plan.pass_lists)]
    return replace(plan, intervals=tuple(pass_intervals(entries, [not kept for kept in plan.resident_flags],
                                                        producers, products)))


def slot_turn_plan(plan: Any, slots: Optional[int], max_schedule_passes: int) -> Any:
    """[thru:w5] A segment planned outside every wavefront group, under a declared ``batch_pipeline_slots`` B: each of
    its passes holds by the group rule as a group of one pass (``slot_turns``), serving the B inputs in consecutive
    passes, input slot 0 to B-1, slot 0's with the pass's own load (its run head, the capacity split's every pass, the
    residency composition's first) and every other resident on it. The residency composition keeps its own marks (every
    pass after its first places the regions that pass programs). The pass budget is counted per run. Undeclared, the
    plan itself."""
    if slots is None:
        return plan
    n = int(slots)
    if n * len(plan.pass_lists) > int(max_schedule_passes):
        raise BatchPipelineError(f"batch_pipeline_slots {n}: a segment of {len(plan.pass_lists)} passes per input "
                                 f"needs {n * len(plan.pass_lists)} passes per run, above max_schedule_passes "
                                 f"{int(max_schedule_passes)}; declare a larger pass budget")
    turns = slot_turns(tuple(not resident for resident in plan.resident_flags), n)
    return replace(plan, pass_lists=tuple(plan.pass_lists[q] for q, _b, _head in turns),
                   run_heads=None if plan.residency_applied else tuple(head for _q, _b, head in turns), slots=n,
                   input_slots=tuple((b,) * len(plan.pass_lists[q]) for q, b, _head in turns))


def interval_barriers(passes: Iterable[Tuple[int, Any, Optional[int]]]) -> int:
    """The barriers of a program's passes ``(segment, pass, interval or None)``: per segment one between any two
    intervals, a pass that states no interval being one of its own."""
    held: Dict[int, Set[Tuple[bool, Any]]] = {}
    for segment, q, interval in passes:
        held.setdefault(int(segment), set()).add((interval is None, q if interval is None else int(interval)))
    return sum(len(intervals) - 1 for intervals in held.values())


def stage_pass_census(stages: Iterable[Any]) -> Tuple[int, int]:
    """``(passes, barriers)`` of a built program's neural stages, (0, 0) where none states a pass index."""
    stated = [(int(getattr(s, "schedule_segment_index", None) or 0), int(s.schedule_pass_index), barrier_interval(s))
              for s in stages if getattr(s, "schedule_pass_index", None) is not None]
    passes: Dict[int, int] = {}
    for segment, q, _interval in stated:
        passes[segment] = max(passes.get(segment, 0), q + 1)
    if all(interval is None for _segment, _q, interval in stated):
        return sum(passes.values()), sum(n - 1 for n in passes.values())
    return sum(passes.values()), interval_barriers(stated)


def program_intervals(segments: Iterable[Tuple[int, Optional[Sequence[int]]]]) -> Optional[Tuple[int, ...]]:
    """Per pass of a program, its interval numbered over the whole program (``segments``: per segment its passes and
    their intervals or None), None where no segment states any."""
    segments = list(segments)
    if all(intervals is None for _count, intervals in segments):
        return None
    out: List[int] = []
    for count, intervals in segments:
        first = out[-1] + 1 if out else 0
        out.extend(first + int(e) for e in (range(int(count)) if intervals is None else intervals))
    return tuple(out)


def barrier_interval(stage: Any) -> Optional[int]:
    """The barrier interval a built stage states, None where every pass ends with a barrier."""
    interval = getattr(stage, SCHEDULE_BARRIER_INTERVAL, None)
    return None if interval is None else int(interval)


def mark_barrier_intervals(stages: Iterable[Any], intervals: Optional[Sequence[int]]) -> None:
    """State each stage's interval by its pass index (``intervals``: per pass of the segment, None: undeclared)."""
    if intervals is None:
        return
    for stage in stages:
        setattr(stage, SCHEDULE_BARRIER_INTERVAL, int(intervals[int(stage.schedule_pass_index)]))


def position_intervals(stages: Sequence[Any], positions: Sequence[int]) -> Optional[Tuple[int, ...]]:
    """Per pass position of a built program (``positions``: each stage's), its interval numbered over the program: the
    consecutive positions of one stated interval share one number. None where no stage states an interval."""
    if all(barrier_interval(stage) is None for stage in stages):
        return None
    out: List[int] = []
    last: Optional[Tuple[Any, int]] = None
    for stage, position in zip(stages, positions):
        if position < len(out):  # another input slot's stage of a pass already read
            continue
        interval = barrier_interval(stage)
        own = None if interval is None else (getattr(stage, "schedule_segment_index", None), interval)
        out.append(0 if not out else out[-1] + (0 if own is not None and own == last else 1))
        last = own
    return tuple(out)
