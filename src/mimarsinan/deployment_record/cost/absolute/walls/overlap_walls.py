"""The time that weight writes and transfers of carried values add beside the computation (``mapping/support/overlap``).

An interval of a batch lasts as long as the longer of its computation and of the writes and transfers assigned to it, one
after another; its barrier follows. So beside the steps, which the compute time prices, an interval adds what its writes
and transfers take beyond them, and the writes and transfers that the schedule leaves alone add their whole time. A
written byte takes its load's write wall over the load's bytes, a moved byte the store's time per byte."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from mimarsinan.deployment_record.cost.absolute.walls.write_walls import pass_write_times
from mimarsinan.deployment_record.cost.compute_time import pass_compute_walls
from mimarsinan.deployment_record.platform_physics.hosts.store import CHIP, STORE_TIME, owner
from mimarsinan.deployment_record.schema.provenance import Band
from mimarsinan.mapping.support.overlap import TRANSFER_BYTES, OverlapSchedule, moved_alone, moved_beside

Triple = Tuple[float, float, float]


class OverlapPrice(NamedTuple):
    """The exposed time per inference of the writes and of the transfers, None where they do not overlap, or a refusal."""

    writes: Optional[Band] = None
    transfers: Optional[Band] = None
    refusal: str = ""


def _triple(band: Band) -> Triple:
    return band.low, band.nominal, band.high


def _band(values: Sequence[float], share: float, basis: str) -> Band:
    low, nominal, high = (v * share for v in values)
    return Band(low, nominal, high, basis)


def price_overlap(schedule: OverlapSchedule, census: Any, walls: Sequence[Band], computes: Sequence[Band],
                  physics: Any, batch: float) -> OverlapPrice:
    """The schedule's exposed times per inference of a batch of ``batch`` inferences, corner by corner (``walls``: per
    pass its load's write wall, ``computes``: per pass its steps' time)."""
    if sum(i.passes for load in schedule.loads for i in load) != len(computes):
        return OverlapPrice(refusal="the overlap schedule states other passes than the period census")
    moves = schedule.budget.transfer_bytes is not None
    store: Triple = (0.0, 0.0, 0.0)
    if moves and any(i.into or i.out for load in schedule.loads for i in load):
        if owner(physics) != CHIP or not physics.has(STORE_TIME):
            return OverlapPrice(refusal=f"{TRANSFER_BYTES}: values move beside the computation at the time per byte of a "
                                        f"store of the chip, and this chip declares no {STORE_TIME}")
        store = _triple(physics.band(STORE_TIME))
    rate = _load_rates(schedule, census, walls)
    beside: Dict[Tuple[int, int, int], List[Triple]] = {}
    alone = [0.0, 0.0, 0.0]
    for w in schedule.writes:
        time = tuple(w.size * r for r in rate[w.load])
        if w.beside:
            beside.setdefault((w.at_load, w.run, w.interval), []).append(time)  # type: ignore[arg-type]
        else:
            alone = [a + t for a, t in zip(alone, time)]
    written, moved = list(alone), [0.0, 0.0, 0.0]
    q = 0
    for index, load in enumerate(schedule.loads):
        steps = []
        for interval in load:
            # the low exposure pairs the shortest writes and transfers with the longest steps, the high one the other ends
            steps.append([sum(getattr(c, end) for c in computes[q:q + interval.passes]) for end in ("high", "nominal", "low")])
            q += interval.passes
        if moves:
            moved = [m + moved_alone(load) * t for m, t in zip(moved, store)]
        for run in range(schedule.budget.runs):
            for e, step in enumerate(steps):
                size = moved_beside(load, schedule.budget.runs, run, e) if moves else 0
                writes = beside.get((index, run, e), ())
                if not size and not writes:
                    continue
                for k in range(3):
                    over = max(0.0, size * store[k] - step[k])
                    moved[k] += over
                    written[k] += max(0.0, size * store[k] + sum(w[k] for w in writes) - step[k]) - over
    share, names = 1.0 / batch, "what an interval's transfers and writes take beyond its steps"
    return OverlapPrice(
        None if schedule.budget.write_bytes is None or not schedule.writes else _band(
            written, share, f"writes beside computation: sum of {names}, and the writes alone / K"),
        None if not moves else _band(
            moved, share, f"transfers beside computation: sum of {names}, and the transfers alone / K"))


def overlap_exposure(schedule: OverlapSchedule, census: Any, physics: Any, policy: Any, extents: Any,
                     compute_sealed: bool, pass_sops: Any = None, walls: Any = None) -> OverlapPrice:
    """``price_overlap`` over a period census's own walls, or why it is refused."""
    if not compute_sealed:
        return OverlapPrice(refusal="writes and transfers hide behind compute, and this census states no compute steps")
    priced, _producer, reason = pass_write_times(census, physics, policy, extents) if walls is None else walls.walls(
        census, physics, policy, extents)
    computes, no_compute = pass_compute_walls(physics, census, pass_sops)
    if priced is None or computes is None:
        return OverlapPrice(refusal=reason if priced is None else no_compute)
    return price_overlap(schedule, census, priced, computes, physics, policy.inferences_per_period)


def _load_rates(schedule: OverlapSchedule, census: Any, walls: Sequence[Band]) -> List[Triple]:
    """Per load, the time of one written byte: its pass's write wall over the pass's payload."""
    heads = []
    q = 0
    for load in schedule.loads:
        size = census.passes[q].payload_bytes
        heads.append(tuple(t / size for t in _triple(walls[q])) if size else (0.0, 0.0, 0.0))
        q += sum(i.passes for i in load)
    return heads  # type: ignore[return-value]
