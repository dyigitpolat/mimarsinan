"""A search space declared as typed value ladders, documented from the toolchain's own registry.

Every locus is a ladder of legal values (ints, floats, bools or strings, ordered as declared). A locus may be
conditional: relevant only while another locus holds one of named values (the registry's relevance rule, e.g.
``pipelined_multiplexing`` only under ``position_multiplexing``). An irrelevant locus still carries a value, and
the canonical identity of a candidate (``TypedSpace.identity``) drops it, so two candidates that differ only in
irrelevant loci are one design and cost one evaluation.

A locus that names a registry key takes its description from the registry: the label, the effect, the doc, the
unit and the decision class with its reason ("cost_only: lets soft cores share hard cores; outputs unchanged").
Fixed values come from the run itself (``TypedSpace.fixed``), never from defaults typed here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

LadderValue = Any


@dataclass(frozen=True)
class Ladder:
    """One locus: a name, its legal values in order, what it means and when it is relevant."""

    name: str
    values: Tuple[LadderValue, ...]
    description: str = ""
    unit: str = ""
    #: The registry key this locus sets, when it sets one (its card is then the registry's).
    registry_key: Optional[str] = None
    #: (locus, values): relevant only while that locus holds one of these values.
    relevant_when: Optional[Tuple[str, Tuple[LadderValue, ...]]] = None

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError(f"ladder {self.name!r} declares no value")
        kinds = {type(v) for v in self.values}
        if len(kinds) != 1 or not kinds <= {int, float, bool, str}:
            raise ValueError(f"ladder {self.name!r} must hold values of one of int, float, bool, str; got {kinds}")
        if len(set(self.values)) != len(self.values):
            raise ValueError(f"ladder {self.name!r} repeats a value")

    def card(self) -> str:
        """The description the optimizer reads: the declared text, else the registry's, with the unit."""
        text = self.description or (registry_card(self.registry_key) if self.registry_key else "")
        if self.unit and f"[{self.unit}]" not in text:
            text = f"{text} [{self.unit}]".strip()
        if self.relevant_when:
            locus, vals = self.relevant_when
            text = f"{text} Relevant only while {locus} is one of {list(vals)}; ignored otherwise.".strip()
        return text


@dataclass(frozen=True)
class ObjectiveCard:
    """One objective: its name, direction, unit and meaning (what the number measures, what good looks like)."""

    name: str
    goal: str
    description: str = ""
    unit: str = ""


@dataclass(frozen=True)
class TypedSpace:
    """The ladders, the fixed values of the run, the objectives' cards and the problem in prose."""

    ladders: Tuple[Ladder, ...]
    objectives: Tuple[ObjectiveCard, ...]
    fixed: Mapping[str, Any] = field(default_factory=dict)
    prose: str = ""
    evaluation: str = ""
    seeds: Tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        names = [lad.name for lad in self.ladders]
        if len(set(names)) != len(names):
            raise ValueError("two ladders share a name")
        for lad in self.ladders:
            if lad.relevant_when and lad.relevant_when[0] not in names:
                raise ValueError(f"ladder {lad.name!r} is relevant on an undeclared locus {lad.relevant_when[0]!r}")
        for seed in self.seeds:
            self.check(seed)

    def ladder(self, name: str) -> Ladder:
        for lad in self.ladders:
            if lad.name == name:
                return lad
        raise KeyError(name)

    def relevant(self, config: Mapping[str, Any], name: str) -> bool:
        lad = self.ladder(name)
        if lad.relevant_when is None:
            return True
        locus, vals = lad.relevant_when
        return self.relevant(config, locus) and config.get(locus) in vals

    def check(self, config: Mapping[str, Any]) -> None:
        """Refuses by name a candidate with a missing locus or a value off its ladder."""
        for lad in self.ladders:
            if lad.name not in config:
                raise ValueError(f"locus {lad.name!r} is missing")
            if config[lad.name] not in lad.values or type(config[lad.name]) is not type(lad.values[0]):
                raise ValueError(f"locus {lad.name!r}: {config[lad.name]!r} is not on its ladder {list(lad.values)}")

    def identity(self, config: Mapping[str, Any]) -> Dict[str, Any]:
        """The relevant loci only, in declaration order: equal identities are one design."""
        return {lad.name: config[lad.name] for lad in self.ladders if self.relevant(config, lad.name)}

    def identity_key(self, config: Mapping[str, Any]) -> str:
        return json.dumps(self.identity(config), sort_keys=True)

    def cells(self) -> float:
        """The number of distinct candidates the ladders declare (relevance ignored: an upper bound)."""
        n = 1.0
        for lad in self.ladders:
            n *= len(lad.values)
        return n

    def to_spec(self) -> Dict[str, Any]:
        """The JSON spec the package-side runner builds its candidate model and card from."""
        return {
            "ladders": [{"name": lad.name, "values": list(lad.values), "description": lad.card(),
                         "relevant_when": (None if lad.relevant_when is None
                                           else [lad.relevant_when[0], list(lad.relevant_when[1])])}
                        for lad in self.ladders],
            "objectives": [{"name": o.name, "goal": o.goal,
                            "description": (f"{o.description} [{o.unit}]" if o.unit else o.description)}
                           for o in self.objectives],
            "fixed": dict(self.fixed),
            "prose": self.prose,
            "evaluation": self.evaluation,
            "seeds": [dict(s) for s in self.seeds],
        }


def registry_card(key: str) -> str:
    """A registry key's meaning as one paragraph: label, effect, doc, unit, decision class and its reason, and
    what an absent value means. Refuses by name a key the registry does not hold."""
    from mimarsinan.config_schema.registry import REGISTRY

    try:
        entry = REGISTRY[key]
    except KeyError:
        raise KeyError(f"{key!r} is not a registry key, so it has no card") from None
    parts = [f"{entry.label} ({key})."]
    if entry.effect:
        parts.append(entry.effect.rstrip(".") + ".")
    if entry.doc:
        parts.append(entry.doc.rstrip(".") + ".")
    decision = getattr(entry, "decision_class", None)
    if decision:
        reason = getattr(entry, "decision_reason", None)
        parts.append(f"Decision class: {decision}" + (f" ({reason})." if reason else "."))
    if entry.empty_means:
        parts.append(f"Absent: {entry.empty_means}.")
    if entry.unit:
        parts.append(f"Unit: {entry.unit}.")
    return " ".join(parts)


def ladder_from_registry(key: str, values: Sequence[LadderValue], *, name: Optional[str] = None,
                         relevant_when: Optional[Tuple[str, Tuple[LadderValue, ...]]] = None) -> Ladder:
    """A locus that sets a registry key, its card from the registry."""
    from mimarsinan.config_schema.registry import REGISTRY

    entry = REGISTRY[key]
    return Ladder(name=name or key, values=tuple(values), registry_key=key, unit=entry.unit or "",
                  relevant_when=relevant_when)
