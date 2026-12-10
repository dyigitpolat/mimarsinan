"""A repair target: a model by its builder, at random weights (seed 0), with the fixed input its census used."""

from __future__ import annotations

import contextlib
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import timm  # pyright: ignore[reportMissingImports]  # optional: the repair layer's model source, not a declared dependency
import torch
import torch.nn as nn
import torchvision.models as tvm


@dataclass(frozen=True)
class RepairTarget:
    """``source`` is ``timm`` or ``torchvision.models``; ``input_shape`` excludes the batch axis."""

    id: str
    name: str
    source: str
    input_shape: Tuple[int, ...]
    builder_kwargs: Dict[str, Any] = field(default_factory=dict)
    num_classes: int = 1000
    decompose_leaf_modules: bool = False
    stop: Dict[str, Any] = field(default_factory=dict)  # the unmodified model's verdict, as its census recorded it

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        out["input_shape"] = list(self.input_shape)
        return out

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "RepairTarget":
        data = dict(data)
        data["input_shape"] = tuple(int(v) for v in data["input_shape"])
        return cls(**data)

    @property
    def builder_call(self) -> str:
        kwargs = ", ".join(f"{k}={v!r}" for k, v in self.builder_kwargs.items())
        if self.source == "timm":
            return f"timm.create_model({self.name!r}{', ' + kwargs if kwargs else ''})"
        return f"torchvision.models.get_model({self.name!r}{', ' + kwargs if kwargs else ''})"


def build_model(target: RepairTarget) -> nn.Module:
    """Seed 0, the target's builder at random weights, eval mode (as the conversion census builds its members)."""
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        if target.source == "torchvision.models":
            model = tvm.get_model(target.name, **target.builder_kwargs)
        elif target.source == "timm":
            model = timm.create_model(target.name, **target.builder_kwargs)
        else:
            raise ValueError(f"unknown model source {target.source!r}")
    return model.eval()


def targets_from_census(roster: Path, side_table: Path, records: Optional[Path] = None) -> Dict[str, RepairTarget]:
    """Every member of a conversion census (roster, side table, and its records for the recorded stop)."""
    members = json.loads(Path(roster).read_text())["members"]
    sides = json.loads(Path(side_table).read_text())["members"]
    stops: Dict[str, Dict[str, Any]] = {}
    if records is not None:
        for line in Path(records).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                stops[row["member"]] = {"outcome": row.get("outcome"), "failure_detail": row.get("failure_detail")}
    out: Dict[str, RepairTarget] = {}
    for member in members:
        side = sides.get(member["id"], {})
        if "input_shape" not in side:
            continue
        out[member["id"]] = RepairTarget(
            id=member["id"], name=member["name"], source=member["source"], input_shape=tuple(side["input_shape"]),
            builder_kwargs=dict(member.get("builder_kwargs") or {}), num_classes=int(member.get("num_classes") or 0),
            decompose_leaf_modules=bool(member.get("decompose_leaf_modules")), stop=stops.get(member["id"], {}),
        )
    return out


__all__ = ["RepairTarget", "build_model", "targets_from_census"]
