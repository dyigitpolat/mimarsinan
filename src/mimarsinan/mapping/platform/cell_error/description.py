"""A chip's published cell write error as data: ``descriptions/<name>.json``.

A description holds the standard deviation of a stored conductance (or weight) against its target, one curve per age
since the write, how a weight is encoded in cells, the programming iterations, how an input is driven, the reading
error of the digitized curves, and the source of each statement. The loader refuses a file that leaves one of them out.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.common.refusal.format_version import is_version

#: How a weight is stored: two cells whose conductances differ by it, or one unit whose error is stated on the weight.
CONDUCTANCE_PAIR, WEIGHT = "conductance_pair", "weight"
ENCODING_KINDS = (CONDUCTANCE_PAIR, WEIGHT)
#: How an input on a grid with an offset (a value is ``code * step - offset``) reaches the cells. ``signed``: as a signed
#: integer, the code minus the grid's zero code, so an error multiplies the value. ``code``: as the unsigned code, so an
#: error also multiplies the offset.
SIGNED_DRIVE, CODE_DRIVE = "signed", "code"
INPUT_DRIVES = (SIGNED_DRIVE, CODE_DRIVE)
#: The weight that takes the full conductance range: the largest weight of its layer.
LAYER_MAX = "layer_max"
FORMAT_VERSION = 1

_DESCRIPTIONS = Path(__file__).resolve().parent / "descriptions"
_FIELDS = frozenset({"format_version", "name", "display_name", "encoding", "programming", "input_drive",
                     "default_curve", "curves", "reading_error", "sources", "assumptions"})
_REQUIRED = _FIELDS - {"programming"}


class CellErrorError(ToolchainRefusal, ValueError):
    """A cell-error description or declaration that states no usable error, refused by name."""


@dataclass(frozen=True)
class ErrorCurve:
    """The standard deviation against the target, at one age since the write (``None``: the source states none)."""

    name: str
    age_s: Optional[float]
    target: Tuple[float, ...]
    std: Tuple[float, ...]

    def at(self, targets: np.ndarray) -> np.ndarray:
        """The std at ``targets``: linear between the points, the end value beyond them."""
        return np.interp(np.asarray(targets, dtype=np.float64), self.target, self.std)


@dataclass(frozen=True)
class CellErrorDescription:
    """One shipped description (see the module docstring)."""

    name: str
    kind: str
    curves: Mapping[str, ErrorCurve]
    default_curve: str
    #: How the chip drives an input whose grid has an offset (``INPUT_DRIVES``).
    input_drive: str
    g_min: float = 0.0
    g_max: float = 1.0
    #: The factor the programming iterations put on every curve (1.0 where the curves hold at them).
    iteration_factor: float = 1.0

    def curve(self, name: Optional[str] = None) -> ErrorCurve:
        """The named curve (``None``: the default one), refused by name where the description has none."""
        key = self.default_curve if name is None else str(name)
        if key not in self.curves:
            raise CellErrorError(f"cell error {self.name!r} publishes no curve {key!r}; its curves are "
                                 f"{sorted(self.curves)}")
        return self.curves[key]


def _require(condition: bool, name: str, message: str) -> None:
    if not condition:
        raise CellErrorError(f"cell error {name!r}: {message}")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _curve(owner: str, name: str, data: Any) -> ErrorCurve:
    _require(isinstance(data, Mapping) and {"age_s", "target", "std"} <= set(data), owner,
             f"curve {name!r} states its age_s, its targets and their std")
    target, std = tuple(data["target"]), tuple(data["std"])
    _require(len(target) == len(std) >= 2 and all(map(_number, target + std)), owner,
             f"curve {name!r} needs one finite std per target, at least two")
    _require(all(a < b for a, b in zip(target, target[1:])), owner, f"curve {name!r}: its targets must increase")
    _require(all(v >= 0 for v in std), owner, f"curve {name!r}: a std is negative")
    age = data["age_s"]
    _require(age is None or (_number(age) and age >= 0), owner, f"curve {name!r}: age_s {age!r} is no age")
    _require(age is not None or bool(data.get("note")), owner, f"curve {name!r}: an age the source does not state "
                                                               "needs a note that says so")
    return ErrorCurve(name, None if age is None else float(age), tuple(map(float, target)), tuple(map(float, std)))


def _iteration_factor(owner: str, programming: Any) -> float:
    if programming is None:
        return 1.0
    _require(isinstance(programming, Mapping) and
             {"iterations", "std_by_iterations", "curves_at_iterations"} <= set(programming), owner,
             "programming states its iterations, the std by iterations and the iterations its curves hold at")
    table = programming["std_by_iterations"]
    used, reference = str(programming["iterations"]), str(programming["curves_at_iterations"])
    _require(isinstance(table, Mapping) and used in table and reference in table
             and all(_number(v) and v > 0 for v in table.values()), owner,
             f"std_by_iterations needs a positive std at {used} and at {reference} iterations")
    return float(table[used]) / float(table[reference])


def description_from(data: Any, *, name: str) -> CellErrorDescription:
    """The description a JSON object states, every field judged."""
    _require(isinstance(data, Mapping), name, "a description is a JSON object")
    unknown, missing = sorted(set(data) - _FIELDS), sorted(_REQUIRED - set(data))
    _require(not unknown and not missing, name, f"unknown fields {unknown}, missing fields {missing}")
    _require(is_version(data["format_version"], FORMAT_VERSION), name,
             f"format_version {data['format_version']!r} is not {FORMAT_VERSION}")
    _require(data["name"] == name, name, f"the file states the name {data['name']!r}")
    encoding = data["encoding"]
    _require(isinstance(encoding, Mapping) and encoding.get("kind") in ENCODING_KINDS, name,
             f"encoding.kind must be one of {list(ENCODING_KINDS)}")
    _require(encoding.get("full_scale") == LAYER_MAX, name, f"encoding.full_scale must be {LAYER_MAX!r}: one scale per "
             "layer, or the error would depend on how the layer is cut")
    pair = encoding["kind"] == CONDUCTANCE_PAIR
    low, high = (encoding.get("g_min"), encoding.get("g_max")) if pair else (0.0, 1.0)
    if not (_number(low) and _number(high)) or not 0 <= float(low or 0.0) < float(high or 0.0):
        raise CellErrorError(f"cell error {name!r}: a conductance pair states 0 <= g_min < g_max")
    drive = data["input_drive"]
    _require(isinstance(drive, Mapping) and drive.get("kind") in INPUT_DRIVES, name,
             f"input_drive.kind must be one of {list(INPUT_DRIVES)}")
    curves = {str(k): _curve(name, str(k), v) for k, v in dict(data["curves"]).items()}
    _require(data["default_curve"] in curves, name, f"default_curve {data['default_curve']!r} is no curve of it")
    for field in ("sources", "assumptions", "reading_error"):
        _require(bool(data[field]), name, f"{field} is empty")
    _require(all(isinstance(s, Mapping) and all(s.get(k) for k in ("source", "location", "quote", "states"))
                 for s in data["sources"]), name, "each source states its location, its quote and what it states")
    return CellErrorDescription(
        name=name, kind=str(encoding["kind"]), curves=MappingProxyType(curves), default_curve=str(data["default_curve"]),
        input_drive=str(drive["kind"]), g_min=float(low or 0.0), g_max=float(high or 0.0),
        iteration_factor=_iteration_factor(name, data.get("programming")))


def shipped_cell_errors() -> Tuple[str, ...]:
    """The names of the shipped descriptions."""
    return tuple(sorted(p.stem for p in _DESCRIPTIONS.glob("*.json")))


def load_cell_error(name: str) -> CellErrorDescription:
    """The shipped description ``name``, refused by name where none ships."""
    if name not in shipped_cell_errors():
        raise CellErrorError(f"no cell-error description {name!r} ships; the shipped ones are "
                             f"{list(shipped_cell_errors())}")
    return description_from(json.loads((_DESCRIPTIONS / f"{name}.json").read_text(encoding="utf-8")), name=name)
