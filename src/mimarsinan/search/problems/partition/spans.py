"""What a group of consecutive levels costs: one copies rule, shared by every partition planner.

A group's copies follow from one number, the passes it aims at: every layer holds ``ceil(instances / passes)`` copies
(a key that no allotment names holds one). Each distinct set of copies that fits the chip is an option, with its
cores, its programmed bytes and the passes the wavefront rule composes for it; the group costs its writes, its passes
and the values it hands to later groups. Counting the passes is the slow step, so an option starts at a lower bound
and is counted on demand (``settle``); options are ordered by their aim, and the count never falls along them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from mimarsinan.search.problems.partition.instance import ChipCores, Layer, OwnedPasses, PlanTimes, Unit

__all__ = ["Span", "Spans"]


@dataclass
class Span:
    """One candidate group: a unit's levels ``[first, end)`` and, per option, its copies, loads and passes."""

    unit: int
    first: int
    end: int
    layers: Tuple[Layer, ...]
    copies: List[Tuple[int, ...]]
    #: Per option and layer, the cores and the programmed bytes.
    tiles: np.ndarray
    size: np.ndarray
    #: Per option, its passes per run: a lower bound until ``counted``.
    passes: np.ndarray
    counted: np.ndarray
    #: ns per run every option pays: the values that cross the chip boundary, out and in again.
    crossing: float

    @property
    def total_tiles(self) -> np.ndarray:
        return self.tiles.sum(axis=1)


class Spans:
    """Every group a partition of ``units`` may hold on ``chip``, ``inputs`` inputs per run."""

    def __init__(self, units: List[Unit], chip: ChipCores, times: PlanTimes, inputs: int = 1) -> None:
        self.units, self.chip, self.times, self.inputs = units, chip, times, int(inputs)
        self._spans: Dict[Tuple[int, int, int], Optional[Span]] = {}
        self._best: Dict[Tuple[int, int, int], Optional[Tuple[float, int]]] = {}
        self.counts = 0

    def span(self, unit: int, first: int, end: int) -> Optional[Span]:
        """The group's options, or None where one copy of its layers does not fit the chip."""
        key = (unit, first, end)
        if key not in self._spans:
            self._spans[key] = self._build(*key)
        return self._spans[key]

    def _build(self, u: int, first: int, end: int) -> Optional[Span]:
        unit = self.units[u]
        layers = tuple(layer for level in unit.levels[first:end] for layer in level)
        if unit.wave is None:
            return None
        aims = sorted({-(-layer.count // c) for layer in layers for c in range(1, min(layer.count, self.chip.count) + 1)
                       if layer.index is not None} | {max(layer.count for layer in layers)})
        copies: List[Tuple[int, ...]] = []
        tiles: List[List[int]] = []
        size: List[List[float]] = []
        for aim in reversed(aims):  # from one copy up: the first set above the chip ends the walk
            held = tuple(layer.copies_at(aim) for layer in layers)
            if copies and held == copies[-1]:
                continue
            loads = [unit.load(layer, n) for layer, n in zip(layers, held)]
            if sum(t for t, _ in loads) > self.chip.count:
                break
            copies.append(held)
            tiles.append([t for t, _ in loads])
            size.append([b for _, b in loads])
        if not copies:
            return None
        copies, tiles, size = copies[::-1], tiles[::-1], size[::-1]
        bound = [unit.wave.lower_bound(first, end - 1, self._per_key(unit, layers, held), self.inputs)
                 for held in copies]
        width = sum(w for level in unit.values[first:end] for w, last in level
                    if last >= end or not self.chip.carry_buffer)
        return Span(u, first, end, layers, copies, np.array(tiles), np.array(size), np.array(bound),
                    np.zeros(len(copies), dtype=bool), self.crossing(width))

    def crossing(self, width: int) -> float:
        """ns per run of ``width`` values per input that leave the chip and come back."""
        return 2 * width * self.inputs * self.times.crossing_per_value

    def beside_passes(self, ran: OwnedPasses) -> float:
        """ns per run that a unit without a wavefront takes beside its writes and its passes."""
        return self.crossing(ran.crossing) + ran.levels * self.inputs * self.times.per_level

    @staticmethod
    def _per_key(unit: Unit, layers: Tuple[Layer, ...], held: Tuple[int, ...]) -> Dict:
        return {key: min(n, unit.instances[key]) for layer, n in zip(layers, held) for key in layer.keys}

    def settle(self, span: Span, option: int) -> bool:
        """Count the option's passes; whether that changed its bound. More copies never take more passes, so the
        options behind it (fewer copies) take at least as many."""
        if span.counted[option]:
            return False
        unit = self.units[span.unit]
        assert unit.wave is not None
        before = int(span.passes[option])
        count = unit.wave.passes(span.first, span.end - 1, self._per_key(unit, span.layers, span.copies[option]),
                                 self.inputs)
        self.counts += 1
        span.passes[option:] = np.maximum(span.passes[option:], count)
        span.counted[option] = True
        return count != before

    def reload_cost(self, span: Span) -> np.ndarray:
        """ns per run of each option when the whole group is written every run."""
        return (span.size.sum(axis=1) * self.times.write_per_byte + span.passes * self.times.per_pass + span.crossing)

    def best(self, unit: int, first: int, end: int) -> Optional[Tuple[float, int]]:
        """The copies rule: the option of least time per run with the group alone on the chip, and that time."""
        key = (unit, first, end)
        if key not in self._best:
            span, found = self.span(*key), None
            while span is not None and found is None:
                cost = self.reload_cost(span)
                option = int(np.argmin(cost))
                if span.counted[option]:
                    found = (float(cost[option]), option)
                else:
                    self.settle(span, option)
            self._best[key] = found
        return self._best[key]
