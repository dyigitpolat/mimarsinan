"""The harness block of the optimizer configuration and the registry of repair modes.

``HarnessConfig`` selects one of compilagent's validated archetype harnesses (serial refinement, best-of-N,
evolution, bandit, CASCADE and its ingredient toggles), never the plain tool loop, with the episode's evaluation
budget E and the model. A ``RepairMode`` binds what an episode repairs to the gates that decide it: every mode shares
the source-rewrite backend and the equality gates; the deployability mode adds the chip's mapping verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, TypeVar

from mimarsinan.certification.repair.chip_gate import require_chip_gate

#: compilagent's archetype harnesses validated by its ICCD record (the plain ``pydantic_ai`` loop is not one).
VALIDATED_ARCHETYPES: Tuple[str, ...] = ("archetype_sr", "archetype_bon", "archetype_evo", "archetype_band",
                                         "cascade")

DEFAULT_MODEL = "openrouter:mistralai/mistral-large-2512"


@dataclass(frozen=True)
class HarnessConfig:
    """``harness`` block: ``{"archetype": "cascade", "evaluations": 8, "model": ..., "extra": {"cascade": {...}}}``."""

    archetype: str
    evaluations: int = 8
    model: str = DEFAULT_MODEL
    max_tokens: int = 8000
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.archetype not in VALIDATED_ARCHETYPES:
            raise ValueError(f"harness archetype {self.archetype!r} is not one of compilagent's validated "
                             f"archetypes {VALIDATED_ARCHETYPES}")
        if int(self.evaluations) < 1:
            raise ValueError("the evaluation budget must be at least 1")

    @classmethod
    def from_config(cls, block: Mapping[str, Any]) -> "HarnessConfig":
        known = {"archetype", "evaluations", "model", "max_tokens", "extra"}
        unknown = sorted(set(block) - known)
        if unknown:
            raise ValueError(f"unknown keys in the harness block: {unknown}")
        return cls(**{k: v for k, v in block.items()})

    def request_extra(self, seed: int) -> Dict[str, Any]:
        """The harness request's ``extra``: E as each archetype reads it (best-of-N's N, evolution's budget)."""
        return {"max_candidates": int(self.evaluations), "seed": int(seed), "llm_max_concurrent": 4,
                **dict(self.extra)}

    def serialize(self) -> Dict[str, Any]:
        return {"archetype": self.archetype, "evaluations": int(self.evaluations), "model": self.model,
                "max_tokens": int(self.max_tokens), "extra": dict(self.extra)}


@dataclass(frozen=True)
class RepairMode:
    name: str
    description: str
    gates: Tuple[str, ...]
    host_share_cap: float = 0.55
    needs_chip: bool = False


_MODES: Dict[str, RepairMode] = {}

EQUALITY_GATES: Tuple[str, ...] = (
    "lint", "rewrite runs", "integrity", "traces", "equal to the original",
    "equal to the original at a second weight draw", "conversion test", "converted equals the original",
    "host share",
)


def register_mode(mode: RepairMode) -> None:
    if mode.name in _MODES and _MODES[mode.name] != mode:
        raise ValueError(f"repair mode {mode.name!r} is registered already")
    _MODES[mode.name] = mode


def get_mode(name: str) -> RepairMode:
    try:
        return _MODES[name]
    except KeyError as exc:
        raise KeyError(f"unknown repair mode {name!r}; known: {sorted(_MODES)}") from exc


def modes() -> Tuple[str, ...]:
    return tuple(sorted(_MODES))


register_mode(RepairMode(
    name="conversion_reach",
    description="a model the conversion refuses becomes one it converts, with the original model's outputs",
    gates=EQUALITY_GATES + ("integrity after the checks",),
))
register_mode(RepairMode(
    name="deployability",
    description="a network the chip's mapping rejects becomes one it accepts, with the original network's outputs",
    gates=EQUALITY_GATES + ("chip accepts", "integrity after the checks"),
    needs_chip=True,
))


ChipT = TypeVar("ChipT")


def chip_for(mode: RepairMode, chip: Optional[ChipT]) -> Optional[ChipT]:
    """The chip a mode checks against (``None`` for a mode without the chip gate); the chip gate is not implemented,
    so a mode that needs one is refused by name before any model call."""
    if mode.needs_chip and chip is None:
        raise ValueError(f"repair mode {mode.name!r} needs a chip description")
    if mode.needs_chip:
        require_chip_gate()
    return None


__all__ = ["DEFAULT_MODEL", "EQUALITY_GATES", "HarnessConfig", "RepairMode", "VALIDATED_ARCHETYPES", "chip_for",
           "get_mode", "modes", "register_mode"]
