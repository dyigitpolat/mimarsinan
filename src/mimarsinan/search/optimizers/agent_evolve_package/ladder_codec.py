"""The codec between a flat ladder point and the joint problem's structured candidate.

``LadderCodec`` maps a ladder point to the coordinate vector of the joint problem's own encoding, so the structured
candidate ``{"model_config", "platform_constraints", "deployment_options"}`` is the problem's own ``decode`` of that
vector: one decoding for every backend, with the run's fixed model config, the declared platform's core properties
and the run's ``target_tq`` filled in exactly as for NSGA-II. ``LadderProblem`` is the toolchain problem seen
through the codec: the bridge asks it about flat points and the toolchain answers about structured candidates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from mimarsinan.search.optimizers.agent_evolve_package.toolchain_space import Locus, toolchain_loci
from mimarsinan.search.search_space_description import SearchSpaceDescription


@dataclass(frozen=True)
class LadderCodec:
    """A flat ladder point <-> the joint problem's coordinate vector (and so its structured candidate)."""

    loci: Tuple[Locus, ...]

    @classmethod
    def from_description(cls, description: SearchSpaceDescription, option_axes: Sequence[Any] = ()) -> "LadderCodec":
        return cls(toolchain_loci(description, option_axes))

    def check_against(self, problem: Any) -> None:
        """Refuses by name a problem whose encoding is not the one these loci were built for."""
        if not callable(getattr(problem, "decode", None)):
            raise TypeError(f"{type(problem).__name__} has no decode: the ladder codec serves encoded problems")
        if int(problem.n_var) != len(self.loci):
            raise ValueError(f"the ladders declare {len(self.loci)} coordinates and the problem's encoding has "
                             f"{int(problem.n_var)}: the space was built from another description")

    def to_vector(self, flat: Mapping[str, Any]) -> np.ndarray:
        missing = [lo.name for lo in self.loci if lo.name not in flat]
        if missing:
            raise ValueError(f"loci {missing} are missing")
        return np.array([lo.coordinate(flat[lo.name]) for lo in self.loci], dtype=float)

    def decode(self, problem: Any, flat: Mapping[str, Any]) -> Dict[str, Any]:
        """The structured candidate the problem evaluates: the problem's own decode of the ladder point."""
        return problem.decode(self.to_vector(flat))

    def encode(self, structured: Mapping[str, Any], *, snap: bool = False) -> Dict[str, Any]:
        """The ladder point of a structured candidate; ``snap`` takes the nearest rung of a value off its ladder
        (and the middle rung of a model option the candidate does not name)."""
        model = structured.get("model_config") or {}
        cores = list((structured.get("platform_constraints") or {}).get("cores") or ())
        options = {**(structured.get("platform_constraints") or {}), **(structured.get("deployment_options") or {})}
        flat: Dict[str, Any] = {}
        for lo in self.loci:
            if lo.kind == "arch":
                value = model.get(lo.key, None)
            elif lo.kind == "core":
                if lo.core_type >= len(cores):
                    raise ValueError(f"the candidate declares {len(cores)} core types; locus {lo.name!r} needs more")
                value = cores[lo.core_type].get(lo.key)
            else:
                value = options.get(lo.key)
            if value is None and snap:
                flat[lo.name] = lo.rungs[len(lo.rungs) // 2] if lo.kind == "arch" else lo.rungs[0]
                continue
            flat[lo.name] = lo.rung_of(value, snap=snap)
        return flat


def declared_platform_seed(codec: LadderCodec, problem: Any) -> Optional[Dict[str, Any]]:
    """The run's declared platform as a ladder point (snapped to the nearest rungs), or None when its core-type
    count differs from the searched one (a seed that reshaped the chip would not be the declaration)."""
    base = getattr(problem, "fixed_platform_constraints", None) or {}
    cores = list(base.get("cores") or ())
    n_types = len({lo.core_type for lo in codec.loci if lo.kind == "core"})
    if n_types and len(cores) != n_types:
        return None
    structured = {"model_config": getattr(problem, "fixed_model_config", None) or {},
                  "platform_constraints": base, "deployment_options": {}}
    return codec.encode(structured, snap=True)


class LadderProblem:
    """The toolchain problem asked about flat ladder points: each answer is the problem's about the structured
    candidate the codec decodes the point to (with the run's fixed model config in a hardware-only search)."""

    def __init__(self, problem: Any, codec: LadderCodec):
        codec.check_against(problem)
        self.inner, self.codec = problem, codec

    def structured(self, flat: Mapping[str, Any]) -> Dict[str, Any]:
        return self.codec.decode(self.inner, flat)

    @property
    def objectives(self):
        return self.inner.objectives

    @property
    def evaluation_budget(self):
        return getattr(self.inner, "evaluation_budget", None)

    def validate(self, flat):
        return self.inner.validate(self.structured(flat))

    def validate_detailed(self, flat):
        return self.inner.validate_detailed(self.structured(flat))

    def evaluate(self, flat):
        return self.inner.evaluate(self.structured(flat))

    def constraint_violation(self, flat):
        return self.inner.constraint_violation(self.structured(flat))

    def meta(self, flat):
        return self.inner.meta(self.structured(flat))

    def violation_terms(self, flat):
        terms = getattr(self.inner, "violation_terms", None)
        return terms(self.structured(flat)) if callable(terms) else {}


__all__ = ["LadderCodec", "LadderProblem", "declared_platform_seed"]
