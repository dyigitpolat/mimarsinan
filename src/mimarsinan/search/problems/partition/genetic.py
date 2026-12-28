"""COMPASS's partition search (Park et al., "COMPASS: A Compiler Framework for Resource-Constrained Crossbar-Array Based
In-Memory Deep Learning Accelerators", arXiv 2501.06780, Section III-C and Algorithm 1), on the toolchain's cuts.

A chromosome is the list of cut positions of the whole program; the end of a unit is always a cut. Its fitness is the
sum of its partitions' times. Each generation keeps the ``selected`` fittest of ``population`` chromosomes and refills
the rest by mutating random ones of them. A partition's score is its time over the time that the population expects for
the same levels (each level carries its partition's time divided by its length, averaged over the population), so the
worst partition is the one others cut better. One of four mutations, with equal odds: merge the worst pair of
neighbours, split the worst partition at random, move one level across the worst partition's cut, or keep the best
partition and redraw the rest. The paper states an early stop without its rule; here the search stops after
``patience`` generations without a better chromosome (None: every generation runs)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from mimarsinan.search.problems.partition.instance import PartitionError
from mimarsinan.search.problems.partition.spans import Spans

__all__ = ["GeneticSearch"]

Chromosome = Tuple[int, ...]
REDRAWS = 50


@dataclass
class GeneticSearch:
    """The search over ``cuts`` (per unit it may cut, its index in ``spans`` and its levels)."""

    spans: Spans
    cuts: Sequence[Tuple[int, int]]
    seed: int = 0
    population: int = 100
    generations: int = 30
    selected: int = 20
    patience: Optional[int] = None
    #: The best fitness of every generation run (ns per run).
    history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.edges = [0]
        self.home: List[int] = []
        for k, (_unit, levels) in enumerate(self.cuts):
            self.edges.append(self.edges[-1] + levels)
            self.home += [k] * levels
        self.levels = self.edges[-1]
        self.ends = [self._valid_ends(i) for i in range(self.levels)]
        self.draw = random.Random(self.seed)

    def run(self) -> Dict[int, List[int]]:
        """The fittest partition found: per unit, its cut positions from 0 to its levels."""
        if not self.levels:
            return {}
        pool = [self._random(0, self.levels) for _ in range(self.population)]
        self.history = []
        for _ in range(self.generations):
            pool.sort(key=self.fitness)
            self.history.append(self.fitness(pool[0]))
            if self.patience is not None and len(self.history) > self.patience and (
                    self.history[-1] >= self.history[-1 - self.patience]):
                break
            expected = self._expected(pool)
            kept = pool[:self.selected]
            pool = kept + [self._mutated(kept, expected) for _ in range(self.population - self.selected)]
        best = min(pool, key=self.fitness)
        return {unit: [c - self.edges[k] for c in best if self.edges[k] <= c <= self.edges[k + 1]]
                for k, (unit, _levels) in enumerate(self.cuts)}

    def fitness(self, cuts: Chromosome) -> float:
        return sum(self._time(a, b) for a, b in zip(cuts, cuts[1:]))

    def _time(self, a: int, b: int) -> float:
        k = self.home[a]
        found = self.spans.best(self.cuts[k][0], a - self.edges[k], b - self.edges[k])
        assert found is not None
        return found[0]

    def _valid_ends(self, start: int) -> List[int]:
        """The paper's validity map: where a partition that starts at ``start`` may end."""
        k = self.home[start]
        unit, base = self.cuts[k][0], self.edges[k]
        out = []
        for end in range(start + 1, self.edges[k + 1] + 1):
            if self.spans.span(unit, start - base, end - base) is None:
                break
            out.append(end)
        return out

    def _random(self, start: int, stop: int) -> Chromosome:
        """Random valid cuts from ``start`` to ``stop``."""
        found = self._try_random(start, stop)
        if found is None:
            raise PartitionError(f"no partition of the levels {start} to {stop - 1} fits the chip")
        return found

    def _try_random(self, start: int, stop: int) -> Optional[Chromosome]:
        for _ in range(REDRAWS):
            cuts = [start]
            while cuts[-1] < stop:
                ends = [e for e in self.ends[cuts[-1]] if e <= stop]
                if not ends:
                    break
                cuts.append(self.draw.choice(ends))
            if cuts[-1] == stop:
                return tuple(cuts)
        return None

    def _expected(self, pool: Sequence[Chromosome]) -> List[float]:
        """The running sum over levels of the time per level that the population expects."""
        mean = [0.0] * self.levels
        for cuts in pool:
            for a, b in zip(cuts, cuts[1:]):
                for level in range(a, b):
                    mean[level] += self._time(a, b) / (b - a) / len(pool)
        total = [0.0]
        for m in mean:
            total.append(total[-1] + m)
        return total

    def _mutated(self, kept: Sequence[Chromosome], expected: Sequence[float]) -> Chromosome:
        """A mutation of a random kept chromosome that is valid (redrawn until one is)."""
        while True:
            cuts = self.draw.choice(kept)
            made = self._mutation(cuts, expected)
            if made is not None and all(b in self.ends[a] for a, b in zip(made, made[1:])):
                return made

    def _mutation(self, cuts: Chromosome, expected: Sequence[float]) -> Optional[Chromosome]:
        parts = list(zip(cuts, cuts[1:]))

        def score(group: Sequence[Tuple[int, int]]) -> float:
            return sum(self._time(a, b) for a, b in group) / (expected[group[-1][1]] - expected[group[0][0]])

        worst = max(range(len(parts)), key=lambda p: score([parts[p]]))
        kind = self.draw.randrange(4)
        if kind == 0:
            pairs = sorted(range(len(parts) - 1), key=lambda p: -score(parts[p:p + 2]))
            for p in pairs:
                if parts[p + 1][1] in self.ends[parts[p][0]]:
                    return tuple(c for c in cuts if c != parts[p][1])
        elif kind == 1:
            a, b = parts[worst]
            if b - a > 1:
                return tuple(sorted(cuts + (self.draw.randrange(a + 1, b),)))
        elif kind == 2:
            at = parts[worst if worst < len(parts) - 1 else worst - 1][1] if len(parts) > 1 else 0
            if at not in self.edges:
                return tuple(sorted({c if c != at else at + self.draw.choice((-1, 1)) for c in cuts}))
        else:
            a, b = parts[min(range(len(parts)), key=lambda p: score([parts[p]]))]
            left, right = self._try_random(0, a) if a else (0,), self._try_random(b, self.levels)
            if left and right:
                return left + right
        return None
