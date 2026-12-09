"""The deployment plan of one network on one chip as a search problem: which layers' weight banks share one copy.

A network larger than the chip runs in passes. Under position multiplexing a convolution's weight bank keeps one copy
that serves its output positions in turn (more passes, no rewrite of that bank's weights); without it every position
gets its own copy, written between passes where the chip cannot hold them all (few passes, many written cells). The
declared mask ``multiplexed_layers`` makes that choice per layer, so the plan space is one yes/no per bank-backed
layer (2^L plans), with the two settings of the old one-key choice (``position_multiplexing`` absent or true) at its
two corners. Every key the plan sets is cost-only (the registry's decision class): by the invariance theorem every
plan's outputs equal the single-pass program's bit for bit, and the per-deployment check labels each built plan.

Free of workloads: the caller hands in the shape-only layout's softcores, the core geometry and a pricing callable
(``price(declared) -> PlanCost``: the planner and the cost estimate on the caller's chip, host and batch). This
module derives the layer facts (positions, tiles of one copy, tiles unrolled), the typed space and its card, and the
per-layer feedback (``layer_pass_census``: passes and written cells per layer from the scheduled program).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from mimarsinan.search.optimizers.agent_evolve_package.space import (
    Ladder, ObjectiveCard, TypedSpace, ladder_from_registry)
from mimarsinan.search.problem import CandidateInfeasibleError, ValidationResult
from mimarsinan.search.results import ObjectiveSpec

#: The registry keys a plan sets: the one-key choice and the per-layer mask (both cost-only).
MULTIPLEXING_KEY, MASK_KEY = "position_multiplexing", "multiplexed_layers"
#: A layer's locus name: ``share_<perceptron index>``.
LOCUS_PREFIX = "share_"


@dataclass(frozen=True)
class LayerFacts:
    """One bank-backed layer (a perceptron whose instances read a shared weight bank) on one core geometry."""

    layer: int
    name: str
    positions: int  # instances of its bank: the output positions one copy would serve in turn
    banks: int  # weight banks of the layer (a wide kernel splits into several)
    fan_in: int
    fan_out: int
    tiles_per_copy: int  # cores one copy of every bank of the layer takes
    tiles_unrolled: int  # cores a copy per position takes

    @property
    def locus(self) -> str:
        return f"{LOCUS_PREFIX}{self.layer}"

    def record(self) -> Dict[str, Any]:
        return {"layer": self.layer, "name": self.name, "positions": self.positions, "banks": self.banks,
                "fan_in": self.fan_in, "fan_out": self.fan_out, "tiles_per_copy": self.tiles_per_copy,
                "tiles_unrolled": self.tiles_unrolled}


def _tiles(spec: Any, axons: int, neurons: int) -> int:
    return -(-int(spec.input_count) // axons) * -(-int(spec.output_count) // neurons)


def layer_facts(softcores: Sequence[Any], axons: int, neurons: int) -> Tuple[LayerFacts, ...]:
    """Per bank-backed perceptron of the shape-only layout, in perceptron order, on cores of ``axons`` x
    ``neurons``: its positions, banks, kernel shape, the tiles of one copy and the tiles unrolled."""
    by_layer: Dict[int, list] = {}
    for spec in softcores:
        if getattr(spec, "bank_id", None) is not None and getattr(spec, "perceptron_index", None) is not None:
            by_layer.setdefault(int(spec.perceptron_index), []).append(spec)
    facts = []
    for layer in sorted(by_layer):
        specs = by_layer[layer]
        first: Dict[int, Any] = {}
        count: Dict[int, int] = {}
        for spec in specs:
            first.setdefault(int(spec.bank_id), spec)
            count[int(spec.bank_id)] = count.get(int(spec.bank_id), 0) + 1
        facts.append(LayerFacts(
            layer=layer, name=str(getattr(specs[0], "name", None) or f"layer {layer}"),
            positions=max(count.values()), banks=len(first), fan_in=int(specs[0].input_count),
            fan_out=int(specs[0].output_count),
            tiles_per_copy=sum(_tiles(s, axons, neurons) for s in first.values()),
            tiles_unrolled=sum(_tiles(s, axons, neurons) for s in specs)))
    return tuple(facts)


def shared_layers(config: Mapping[str, Any], layers: Sequence[LayerFacts]) -> Tuple[int, ...]:
    """The layers a plan shares (its loci set to True), in perceptron order."""
    return tuple(f.layer for f in layers if bool(config.get(f.locus)))


def plan_declaration(config: Mapping[str, Any], layers: Sequence[LayerFacts],
                     extra_keys: Sequence[str] = ()) -> Dict[str, Any]:
    """The platform-constraint keys of a plan: no layer shared is the key absent (every bank a copy per position),
    every layer shared is ``position_multiplexing`` true (the undeclared mask), any other set declares the mask.
    ``extra_keys`` (cost-only yes/no keys relevant under multiplexing) pass through when multiplexing is on."""
    on = shared_layers(config, layers)
    if not on:
        return {}
    declared: Dict[str, Any] = {MULTIPLEXING_KEY: True}
    if len(on) < len(layers):
        declared[MASK_KEY] = list(on)
    for key in extra_keys:
        if bool(config.get(key)):
            declared[key] = True
    return declared


def layer_pass_census(pass_placements: Sequence[Sequence[Tuple[int, int]]], pass_programs: Sequence[Any],
                      softcores: Sequence[Any]) -> Dict[int, Dict[str, float]]:
    """Per perceptron of the scheduled program: the passes it runs in and the cells its passes write, a written
    pass's cells shared out over the perceptrons placed in it by their placed units (the planner's feedback)."""
    out: Dict[int, Dict[str, float]] = {}
    for placements, program in zip(pass_placements, pass_programs):
        layers: Dict[int, int] = {}
        for index, _core in placements:
            layer = getattr(softcores[int(index)], "perceptron_index", None)
            key = -1 if layer is None else int(layer)
            layers[key] = layers.get(key, 0) + 1
        written = 0
        if not getattr(program, "resident", False):
            pinned = getattr(program, "schedule_resident_cores", None) or frozenset()
            written = sum(c for i, c in enumerate(program.core_cells) if i not in pinned)
        total = sum(layers.values()) or 1
        for layer, units in layers.items():
            row = out.setdefault(layer, {"passes": 0, "written_cells": 0.0})
            row["passes"] += 1
            row["written_cells"] += written * units / total
    return out


@dataclass(frozen=True)
class PlanCost:
    """One plan's price: the objectives, the cost terms (the host's share among them), the per-layer census, or the
    planner's or the pricer's refusal by name."""

    objectives: Mapping[str, float] = field(default_factory=dict)
    terms: Mapping[str, Any] = field(default_factory=dict)
    per_layer: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    refusal: Optional[str] = None


#: The objectives a plan is judged by (every one minimized), with what each number means.
PLAN_OBJECTIVES: Tuple[Tuple[str, str], ...] = (
    ("time_per_inference_s", "Time per inference at the declared batch: the batch period over the batch (compute, "
                             "exposed weight writes, host work and link, one host launch per pass), seconds"),
    ("energy_per_inference_mj", "Energy per inference at the declared batch (compute, weight writes, static power "
                                "over the period, the host's work above idle and its link and memory traffic), mJ"),
    ("written_mb_per_inference", "Weight bytes written per inference at the declared batch (the period's rewrites "
                                 "over the batch), MB: the wear and the store traffic a plan causes"),
)


class DeploymentPlanProblem:
    """The plan space of one network on one chip as a ``SearchProblem`` over configurations {locus: bool}.

    ``price`` answers one declaration (the keys ``plan_declaration`` makes); answers are cached by declaration, so a
    repeated plan costs one evaluation. A refusal (the planner's pass budget, a capacity refusal) raises
    ``CandidateInfeasibleError`` with its named reason, the feedback an optimizer reads."""

    def __init__(self, layers: Sequence[LayerFacts], price: Callable[[Dict[str, Any]], PlanCost], *,
                 extra_keys: Sequence[str] = (), objectives: Sequence[Tuple[str, str]] = PLAN_OBJECTIVES):
        if not layers:
            raise ValueError("the network has no bank-backed layer: its plan space is one plan")
        self.layers = tuple(layers)
        self.extra_keys = tuple(extra_keys)
        self._price = price
        self._objectives = tuple(ObjectiveSpec(name, "min") for name, _ in objectives)
        self.cache: Dict[str, PlanCost] = {}

    @property
    def objectives(self) -> Sequence[ObjectiveSpec]:
        return self._objectives

    @property
    def loci(self) -> Tuple[str, ...]:
        return tuple(f.locus for f in self.layers) + self.extra_keys

    def declaration(self, config: Mapping[str, Any]) -> Dict[str, Any]:
        return plan_declaration(config, self.layers, self.extra_keys)

    def validate_detailed(self, config: Mapping[str, Any]) -> ValidationResult:
        missing = [name for name in self.loci if name not in config]
        if missing:
            return ValidationResult(False, f"loci missing: {missing}", "structure")
        wrong = [name for name in self.loci if not isinstance(config[name], bool)]
        if wrong:
            return ValidationResult(False, f"loci {wrong} must be yes/no (True or False)", "structure")
        return ValidationResult(True)

    def validate(self, config: Mapping[str, Any]) -> bool:
        return self.validate_detailed(config).is_valid

    def cost(self, config: Mapping[str, Any]) -> PlanCost:
        declared = self.declaration(config)
        key = json.dumps(declared, sort_keys=True)
        if key not in self.cache:
            self.cache[key] = self._price(declared)
        return self.cache[key]

    def evaluate(self, config: Mapping[str, Any]) -> Dict[str, float]:
        cost = self.cost(config)
        if cost.refusal is not None:
            raise CandidateInfeasibleError(cost.refusal)
        return {spec.name: float(cost.objectives[spec.name]) for spec in self._objectives}

    def constraint_violation(self, config: Mapping[str, Any]) -> float:
        return 0.0 if self.validate(config) and self.cost(config).refusal is None else 1.0

    def meta(self, config: Mapping[str, Any]) -> Dict[str, Any]:
        """The feedback beside the objectives: the cost terms (the host's share among them) and, per layer, its
        choice, its passes and the megabytes its passes write."""
        cost = self.cost(config)
        per_layer = {}
        for f in self.layers:
            row = cost.per_layer.get(f.layer) or {}
            per_layer[f.locus] = {"shared": bool(config.get(f.locus)), "passes": row.get("passes"),
                                  "written_mb": row.get("written_mb")}
        return {"declaration": self.declaration(config), "terms": dict(cost.terms), "per_layer": per_layer,
                "refusal": cost.refusal}


def corner_configs(layers: Sequence[LayerFacts], extra_keys: Sequence[str] = ()) -> Tuple[Dict[str, Any], ...]:
    """The two settings of the one-key choice: no layer shared (key absent) and every layer shared (key true)."""
    return tuple({**{f.locus: value for f in layers}, **{k: False for k in extra_keys}} for value in (False, True))


def plan_typed_space(layers: Sequence[LayerFacts], *, prose: str, evaluation: str,
                     extra_keys: Sequence[str] = (), objectives: Sequence[Tuple[str, str]] = PLAN_OBJECTIVES,
                     fixed: Optional[Mapping[str, Any]] = None):
    """The plan space as typed yes/no ladders for the AgentEvolve package backend: one locus per layer, described by
    its facts, the extra cost-only keys with their registry cards, the objectives' cards and the problem in prose
    (the caller's chip, batch and host first, then the space's own structure). The seeds are both settings of the
    one-key choice."""
    ladders = [Ladder(
        name=f.locus, values=(False, True),
        description=(f"Layer {f.layer} ({f.name}): kernel fan-in {f.fan_in} x fan-out {f.fan_out}, {f.positions} "
                     f"output positions, {f.banks} weight bank(s). True: one copy of {f.tiles_per_copy} core(s) "
                     f"serves the {f.positions} positions in turn (passes grow with the positions, this layer's "
                     f"weights are never rewritten). False: a copy per position, {f.tiles_unrolled} core(s) in all, "
                     f"few passes, rewritten between passes where the chip cannot hold them."))
        for f in layers]
    ladders += [ladder_from_registry(key, (False, True)) for key in extra_keys]
    table = "\n".join(
        f"  layer {f.layer}: positions {f.positions}, fan-in {f.fan_in}, fan-out {f.fan_out}, "
        f"cores per copy {f.tiles_per_copy}, cores unrolled {f.tiles_unrolled}" for f in layers)
    structure = (
        "Every plan is cost-only: the outputs of every plan equal the single-pass program's bit for bit (the "
        "toolchain's invariance theorem; each built plan is labelled by its per-deployment check), so only time, "
        "energy and writes differ. A shared layer costs about its positions in passes (each pass pays a host launch "
        "and the chip's pass overheads) and writes none of its weights. An unrolled layer takes its cores-unrolled "
        "count, which the chip holds only in part: the rest is rewritten every batch, so its write cost per "
        "inference falls with the batch. The layers interact only through the chip's cores: unrolled layers that "
        "fit beside each other share passes. The two corners (every layer unrolled, every layer shared) are the old "
        "one-key settings and the seeds.\nLayer table (the shape-only layout on the chip's core geometry):\n" + table)
    space = TypedSpace(
        ladders=tuple(ladders),
        objectives=tuple(ObjectiveCard(name, "min", text) for name, text in objectives),
        fixed=dict(fixed or {}), prose=f"{prose}\n\n{structure}", evaluation=evaluation,
        seeds=corner_configs(layers, extra_keys))
    return space
