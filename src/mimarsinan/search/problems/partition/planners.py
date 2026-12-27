"""The partition planners behind one interface: a problem in, a ``PartitionPlan`` out.

Every planner cuts the same units at the same positions (between levels), takes the copies of a group from the same
rule and is priced by the same times, so two plans differ in the partition alone, and in the layers that stay for the
one planner that may keep some. ``layerwise`` and ``greedy`` are COMPASS's baselines, ``genetic`` its search
(``genetic.GeneticSearch``), ``exact`` the dynamic program over every partition, ``stationary`` the same program with
layers that stay on fixed cores over every group and batch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec
from mimarsinan.search.problems.partition.exact import RESIDENT, ExactPartition, copies_of
from mimarsinan.search.problems.partition.genetic import GeneticSearch
from mimarsinan.search.problems.partition.instance import ChipCores, PartitionError, PlanTimes, partition_units
from mimarsinan.search.problems.partition.plan import Group, PartitionPlan, priced
from mimarsinan.search.problems.partition.spans import Spans

__all__ = ["PLANNERS", "PartitionProblem"]


@dataclass
class PartitionProblem:
    """One program on one chip, ``inputs`` inputs per run; its spans are counted once for every planner."""

    softcores: Sequence[LayoutSoftCoreSpec]
    producers: Sequence[Collection[int]]
    chip: ChipCores
    times: PlanTimes
    inputs: int = 1
    runs: Optional[Sequence[int]] = None
    spans: Spans = field(init=False)
    exact: ExactPartition = field(init=False)

    def __post_init__(self) -> None:
        units = partition_units(self.softcores, self.producers, self.chip, self.runs)
        self.spans = Spans(units, self.chip, self.times, self.inputs)
        self.exact = ExactPartition(self.spans)

    def cuts(self) -> List[Tuple[int, int]]:
        """The units the planners cut, with their levels: (unit, levels)."""
        return [(u, len(unit.levels)) for u, unit in enumerate(self.spans.units) if unit.wave is not None]

    def plan_of(self, cuts: Mapping[int, Sequence[int]]) -> PartitionPlan:
        """The plan of a stated partition (per unit, its cut positions from 0 to its levels) at the copies rule."""
        groups: List[Group] = []
        for u, unit in enumerate(self.spans.units):
            if unit.wave is None:
                (tiles, size), ran = self.chip.load(unit.specs), unit.owned_passes(self.chip.count)
                if ran is None:
                    raise PartitionError(f"segment {unit.segment} packs on no pass of the chip's "
                                         f"{self.chip.count} cores")
                groups.append(Group(u, 0, len(unit.levels), {}, frozenset(), tiles, 0, ran.passes * self.inputs,
                                    size, self.spans.beside_passes(ran)))
                continue
            for first, end in zip(cuts[u], cuts[u][1:]):
                best, span = self.spans.best(u, first, end), self.spans.span(u, first, end)
                if best is None or span is None:
                    raise PartitionError(f"the levels {first} to {end - 1} of unit {u} do not fit the chip together")
                option = best[1]
                groups.append(Group(u, first, end, copies_of(span, option), frozenset(), int(span.total_tiles[option]),
                                    0, int(span.passes[option]), float(span.size[option].sum()), span.crossing))
        return priced(self.spans, groups)


def layerwise(problem: PartitionProblem) -> PartitionPlan:
    """One level per group."""
    return problem.plan_of({u: range(levels + 1) for u, levels in problem.cuts()})


def greedy(problem: PartitionProblem) -> PartitionPlan:
    """As many consecutive levels per group as fit the chip."""
    cuts: Dict[int, List[int]] = {}
    for u, levels in problem.cuts():
        at = cuts.setdefault(u, [0])
        while at[-1] < levels:
            end = at[-1] + 1
            while end < levels and problem.spans.span(u, at[-1], end + 1) is not None:
                end += 1
            at.append(end)
    return problem.plan_of(cuts)


def genetic(problem: PartitionProblem, seed: int = 0) -> PartitionPlan:
    """COMPASS's genetic search with its published parameters."""
    return problem.plan_of(GeneticSearch(problem.spans, problem.cuts(), seed=seed).run())


def exact(problem: PartitionProblem) -> PartitionPlan:
    """The best partition, every group reloaded or the whole program loaded once."""
    return priced(problem.spans, problem.exact.solve([0, RESIDENT])[1])


def stationary(problem: PartitionProblem) -> PartitionPlan:
    """The best partition together with the layers that stay on the chip, over every number of cores for them."""
    return priced(problem.spans, problem.exact.solve([RESIDENT, *range(problem.chip.count + 1)])[1])


#: Every planner by name.
PLANNERS: Mapping[str, Callable[[PartitionProblem], PartitionPlan]] = {
    "layerwise": layerwise, "greedy": greedy, "genetic": genetic, "exact": exact, "stationary": stationary}
