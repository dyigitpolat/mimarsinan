"""The toolchain's search space as typed value ladders, and the codec between a ladder point and a candidate.

``typed_space_from_description`` turns a run's :class:`SearchSpaceDescription` (its model options, its core types
and their bounds) and its promoted deployment options into ladders: each model option a ladder of its declared
values, each core type's axons and neurons a ladder of at most ``MAX_RUNGS`` values on the core-dimension grid
inside the declared bounds (geometric, both ends included), each core count a ladder of at most ``MAX_RUNGS``
integers inside its bounds, and each deployment option a ladder of its legal values. Cards come from the config
registry where it holds the key, objective cards from the objective registry, fixed values from the run.

The loci are listed in the joint encoding's own order, so ``ladder_codec`` maps a ladder point onto the problem's
coordinate vector one locus per coordinate.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.deployment_record.objectives import OBJECTIVES
from mimarsinan.search.optimizers.agent_evolve_package.space import (
    Ladder, ObjectiveCard, TypedSpace, registry_card)
from mimarsinan.search.search_space_description import CORE_DIM_GRANULARITY, SearchSpaceDescription

#: The most rungs a numeric ladder holds (a model reads every rung of every ladder in its card).
MAX_RUNGS = 32

_SCALARS = (bool, int, float, str)
_CORE_FIELDS = (("max_axons", "core_axons_bounds"), ("max_neurons", "core_neurons_bounds"),
                ("count", "core_count_bounds"))


def ladder_rungs(lo: float, hi: float, *, grid: Optional[int] = 1, max_rungs: int = MAX_RUNGS) -> Tuple[Any, ...]:
    """At most ``max_rungs`` values inside ``[lo, hi]``, both ends included.

    ``grid`` = an integer step: the values are the grid's lines inside the bounds (all of them when they are few,
    else a geometric selection snapped to the grid, or an even one when the low end is not positive). ``grid`` =
    None: a continuous range, spaced the same way without snapping. Refuses by name bounds that hold no grid line.
    """
    if hi < lo:
        raise ValueError(f"bounds [{lo}, {hi}] are empty")
    if grid is None:
        if hi == lo:
            return (float(lo),)
        n = max_rungs
        if lo > 0:
            vals = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
        else:
            vals = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        vals[0], vals[-1] = float(lo), float(hi)
        return tuple(dict.fromkeys(float(v) for v in vals))
    g = int(grid)
    first, last = int(math.ceil(lo / g)) * g, int(math.floor(hi / g)) * g
    if first > last:
        raise ValueError(f"bounds [{lo}, {hi}] hold no multiple of {g}")
    count = (last - first) // g + 1
    if count <= max_rungs:
        return tuple(range(first, last + 1, g))
    picks: List[int] = []
    for i in range(max_rungs):
        t = i / (max_rungs - 1)
        v = first * (last / first) ** t if first > 0 else first + (last - first) * t
        picks.append(int(round(v / g)) * g)
    picks[0], picks[-1] = first, last
    return tuple(sorted(dict.fromkeys(min(last, max(first, p)) for p in picks)))


@dataclass(frozen=True)
class Locus:
    """One ladder and the coordinate of the joint encoding it sets.

    ``kind`` "arch" (an index into the model option's declared values), "core" (a core type's field, set to the
    rung's value) or "option" (a deployment option: an index into its choices, or the numeric value)."""

    name: str
    kind: str
    key: str
    raw: Tuple[Any, ...]
    rungs: Tuple[Any, ...]
    core_type: int = -1
    indexed: bool = True

    def coordinate(self, rung: Any) -> float:
        i = self.rungs.index(rung)
        return float(i) if self.indexed else float(self.raw[i])

    def rung_of(self, value: Any, *, snap: bool) -> Any:
        """The rung that holds ``value``, else (``snap``) the nearest numeric rung, else the middle rung."""
        for i, v in enumerate(self.raw):
            if v == value and type(v) is type(value) or (_number(v) and _number(value) and v == value):
                return self.rungs[i]
        if not snap:
            raise ValueError(f"locus {self.name!r}: {value!r} is not on its ladder {list(self.raw)}")
        if _number(value) and all(_number(v) for v in self.raw):
            positive = value > 0 and all(v > 0 for v in self.raw)
            dist = [abs(math.log(v / value)) if positive else abs(v - value) for v in self.raw]
            return self.rungs[int(np.argmin(dist))]
        return self.rungs[len(self.rungs) // 2]


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_rungs(values: Sequence[Any]) -> Tuple[Any, ...]:
    """The values themselves when they are scalars of one kind, else their JSON text (one string per value)."""
    kinds = {type(v) for v in values}
    if len(kinds) == 1 and kinds <= set(_SCALARS):
        return tuple(values)
    return tuple(json.dumps(v, sort_keys=True, default=str) for v in values)


def _locus_name(key: str, taken: set) -> str:
    name = key if key.isidentifier() and not key.startswith(("_", "model_")) else "arch_" + "".join(
        c if c.isalnum() else "_" for c in key)
    if name in taken:
        raise ValueError(f"two loci share the name {name!r}; rename the model option {key!r}")
    taken.add(name)
    return name


def toolchain_loci(description: SearchSpaceDescription, option_axes: Sequence[Any] = ()) -> Tuple[Locus, ...]:
    """The loci in the joint encoding's own order: model options, core types, deployment options."""
    loci: List[Locus] = []
    taken: set = set()
    if description.searches_model:
        for key, values in description.arch_options:
            loci.append(Locus(_locus_name(str(key), taken), "arch", str(key), tuple(values), _as_rungs(values)))
    if description.searches_hw:
        for i in range(int(description.num_core_types)):
            for field_name, bounds_attr in _CORE_FIELDS:
                lo, hi = getattr(description, bounds_attr)
                grid = CORE_DIM_GRANULARITY if field_name != "count" else 1
                rungs = ladder_rungs(max(lo, grid if field_name != "count" else 1), hi, grid=grid)
                name = f"core{i}_{field_name}"
                taken.add(name)
                loci.append(Locus(name, "core", field_name, rungs, rungs, core_type=i, indexed=False))
    for axis in option_axes:
        if axis.is_choice:
            raw = tuple(axis.choices)
            loci.append(Locus(_locus_name(axis.key, taken), "option", axis.key, raw, _as_rungs(raw)))
        else:
            lo, hi = axis.bounds
            raw = ladder_rungs(lo, hi, grid=1 if axis.integral else None)
            raw = tuple(int(v) for v in raw) if axis.integral else raw
            loci.append(Locus(_locus_name(axis.key, taken), "option", axis.key, raw, raw, indexed=False))
    return tuple(loci)


# ---------------------------------------------------------------------------------------------- cards and space
def objective_cards(names: Sequence[str]) -> Tuple[ObjectiveCard, ...]:
    """Each objective's direction, meaning and unit, from the objective registry."""
    cards = []
    for name in names:
        spec = OBJECTIVES.get(str(name))
        cards.append(ObjectiveCard(spec.key, spec.direction, spec.doc, spec.unit))
    return tuple(cards)


def run_fixed_values(description: SearchSpaceDescription, *, fixed_model_config: Optional[Mapping[str, Any]] = None,
                     searched: Sequence[str] = ()) -> Dict[str, Any]:
    """What the run fixes and the search does not vary: the weight width, ``target_tq`` and (hardware-only) the
    network's model config. A key a ladder searches is not fixed."""
    fixed: Dict[str, Any] = {"weight_bits": int(description.weight_bits), "target_tq": int(description.target_tq)}
    if not description.searches_model and fixed_model_config:
        fixed["model_config"] = dict(fixed_model_config)
    return {k: v for k, v in fixed.items() if k not in set(searched)}


def _card(lo: Locus, description: SearchSpaceDescription, model_type: str) -> Tuple[str, str, Optional[str]]:
    """(description, unit, registry key) of one locus."""
    if lo.kind == "arch":
        what = f" of the {model_type} network" if model_type else " of the network"
        return (f"Model hyperparameter {lo.key}{what}: the network is built and trained with this value.", "", None)
    if lo.kind == "core":
        n = int(description.num_core_types)
        head = f"Core type {lo.core_type + 1} of {n}: " if n > 1 else "The chip's core type: "
        if lo.key == "count":
            return (head + "how many cores of this geometry the chip holds.", "cores", None)
        return (head + registry_card(lo.key) + f" On a grid of {CORE_DIM_GRANULARITY}.", "", lo.key)
    return ("", REGISTRY[lo.key].unit or "", lo.key)


def _prose(description: SearchSpaceDescription, model_type: str) -> str:
    parts = ["Choose a deployment of a trained neural network onto a neuromorphic chip made of crossbar cores."]
    if description.searches_hw:
        n = int(description.num_core_types)
        parts.append(f"The chip has {n} core type{'s' if n > 1 else ''}: each has an input width (max_axons), an "
                     "output width (max_neurons) and a count. The toolchain tiles every layer onto cores no wider "
                     "than the largest core type and packs the tiles onto the chip's cores.")
    if description.searches_model:
        parts.append("The network's hyperparameters are searched as well: each candidate network is built and "
                     f"trained briefly{' (' + model_type + ')' if model_type else ''}.")
    else:
        parts.append("The network is fixed by the run (its model_config is listed with the fixed values).")
    parts.append("Larger and more numerous cores hold more of the network at once and add cell capacity. "
                 "Smaller cores leave fewer cells unused and need more tiles.")
    return " ".join(parts)


_EVALUATION = ("Maps the network onto the candidate chip with the toolchain's own mapper and reads every objective "
               "off the mapped layout (and, when accuracy is an objective, off a short training of the candidate "
               "network). A candidate the chip cannot hold is refused with the mapper's named reason and remedy.")


def typed_space_from_description(description: SearchSpaceDescription, objectives: Sequence[str],
                                 fixed: Mapping[str, Any], *, option_axes: Sequence[Any] = (),
                                 seeds: Sequence[Mapping[str, Any]] = (), model_type: str = "") -> TypedSpace:
    """The run's search space as ladders, each with its card; the objectives' cards; the run's fixed values."""
    ladders = []
    for lo in toolchain_loci(description, option_axes):
        text, unit, registry_key = _card(lo, description, model_type)
        ladders.append(Ladder(lo.name, lo.rungs, text, unit=unit, registry_key=registry_key))
    return TypedSpace(ladders=tuple(ladders), objectives=objective_cards(objectives), fixed=dict(fixed),
                      prose=_prose(description, model_type), evaluation=_EVALUATION, seeds=tuple(seeds))


__all__ = ["MAX_RUNGS", "Locus", "ladder_rungs", "objective_cards", "run_fixed_values", "toolchain_loci",
           "typed_space_from_description"]
