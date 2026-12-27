"""The write error of one core type's weights, in units of the weight code.

A core type declares ``cell_error: {description, curve[, rewritten_curve]}``. ``curve`` is the error of a cell that stays
written between batches; ``rewritten_curve`` (absent: ``curve``) that of a cell each batch writes again. A core type
without the field is an ideal array.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

import numpy as np

from mimarsinan.mapping.platform.cell_error.description import (
    CONDUCTANCE_PAIR, CellErrorDescription, CellErrorError, ErrorCurve, load_cell_error,
)

#: The core-type field.
CELL_ERROR = "cell_error"
_CURVE_FIELDS = ("curve", "rewritten_curve")


@dataclass(frozen=True)
class CellErrorLaw:
    """The std of a stored weight around its code, for cells that stay written and for cells written again."""

    description: CellErrorDescription
    curve: ErrorCurve
    rewritten_curve: ErrorCurve
    #: The code that takes the full conductance range where it is not the layer's largest (a fixed-scale reading).
    full_scale_code: Optional[float] = None

    def std_of_codes(self, codes: np.ndarray, layer_max: float, *, rewritten: bool) -> np.ndarray:
        """The std, in code units, of weights ``codes`` in a layer whose largest |code| is ``layer_max``."""
        full = float(layer_max if self.full_scale_code is None else self.full_scale_code)
        codes = np.asarray(codes, dtype=np.float64)
        if full <= 0 or np.abs(codes).max(initial=0.0) > full:
            raise CellErrorError(f"cell error {self.description.name!r}: codes up to {np.abs(codes).max(initial=0.0):g} "
                                 f"do not fit a full scale of {full:g}")
        curve = self.rewritten_curve if rewritten else self.curve
        share, d = codes / full, self.description
        if d.kind != CONDUCTANCE_PAIR:
            return curve.at(share) * d.iteration_factor * full
        span = d.g_max - d.g_min
        on, off = curve.at(d.g_min + span * np.abs(share)), curve.at(np.full(codes.shape, d.g_min))
        return np.hypot(on, off) * d.iteration_factor / span * full

    @property
    def ages(self) -> bool:
        """Whether stationary and rewritten cells take different curves."""
        return self.curve != self.rewritten_curve


def law_of(declared: Mapping[str, Any]) -> CellErrorLaw:
    """The law a ``cell_error`` value declares, refused by name where it names no shipped description or curve."""
    description = load_cell_error(str(declared.get("description")))
    curve = description.curve(declared.get("curve"))
    rewritten = declared.get("rewritten_curve")
    return CellErrorLaw(description, curve, curve if rewritten is None else description.curve(rewritten))


def declared_cell_error(core: Mapping[str, Any]) -> Optional[CellErrorLaw]:
    """The write error of a core type, None for an ideal array (no field)."""
    declared = core.get(CELL_ERROR)
    return None if declared is None else law_of(declared)


def cell_error_errors(cores: Any) -> List[str]:
    """Why a core type's cell error refuses at the doors, else []: no shipped description, or no such curve."""
    if not isinstance(cores, (list, tuple)):
        return []
    out = []
    for i, core in enumerate(cores):
        declared = core.get(CELL_ERROR) if isinstance(core, Mapping) else None
        if not isinstance(declared, Mapping) or not isinstance(declared.get("description"), str) \
                or not all(isinstance(declared.get(f, ""), str) for f in _CURVE_FIELDS):
            continue  # the value schema names a malformed value
        try:
            law_of(declared)
        except CellErrorError as exc:
            out.append(f"cores[{i}].{CELL_ERROR}: {exc}")
    return out


def refuse_pipeline_run(cores: Any) -> None:
    """Refuse a deployment run whose cores declare a cell error: its executors and certificates hold ideal arrays, so
    its accuracy would be that of another chip."""
    noisy = [i for i, core in enumerate(cores or ()) if core.get(CELL_ERROR) is not None]
    if noisy:
        raise CellErrorError(
            f"cores {noisy} declare {CELL_ERROR}, and a deployment run computes ideal arrays: build the plan without the "
            "field, then run the built program with it on the array executor (chip_simulation.array_run)")
