"""The write policy a run declares (E192 keys): its batch, overlap, ports, granularity, rate and lifetime floor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.deployment_record.build.write_census import CoreType, core_capacity_of
from mimarsinan.deployment_record.quantities import write_technology as wt
from mimarsinan.deployment_record.quantities.batch_rounds import (
    declared_slots, inferences_per_period, runs_per_batch, serves_batch)
from mimarsinan.mapping.platform.weight_cells import CELLS_PER_WEIGHT, WEIGHT_CELL_ROWS
from mimarsinan.mapping.support.period_census import WRITE_OVERLAP_MODES, natural

WRITE_KEYS = ("inference_batch_K", "write_overlap", "write_ports", "inference_rate_hz", "min_lifetime_hours",
              "min_inference_rate_hz")


class WriteLawError(ToolchainRefusal, ValueError):
    """A write declaration the write law cannot price as declared."""


@dataclass(frozen=True)
class WritePolicy:
    """The run's write declarations, read off its resolved platform."""

    batch_k: int
    overlap_mode: str = "serial"
    shadow_capacity_fraction: float = 0.0
    write_ports: int = 1
    #: The granularity every core type declares (None: undeclared on every type).
    write_granularity: Optional[str] = None
    write_units_in_parallel: int = 1
    #: Why the core types' write declarations cannot be read as one, or None.
    mixed_core_writes: Optional[str] = None
    inference_rate_hz: Optional[float] = None
    min_lifetime_hours: Optional[float] = None
    #: The rate the chip must sustain at its batch (``cost.absolute.walls.rate``).
    min_inference_rate_hz: Optional[float] = None
    #: The chip's declared cores per core type, sorted (the overlapped mode's shadow room is per type);
    #: None where a declared type states no geometry.
    core_capacity: Optional[Tuple[Tuple[CoreType, int], ...]] = None
    #: The chip's declared cores (every type); bounds the most-written core of a census that
    #: states no per-core writes.
    physical_cores: Optional[int] = None
    #: N2: where an operand core type's payloads come from (``host``: a transfer into the chip per inference,
    #: ``on_chip``: the producer's write-back) and their width; None without an operand core type.
    producer_write_source: Optional[str] = None
    payload_bits: Optional[int] = None
    #: N2b: per core geometry its write technology; None where every core type writes by one (the chip's one law).
    core_technologies: Optional[Tuple[wt.CoreTechnology, ...]] = None
    #: [U-C4] The cells one stored weight occupies and those on adjacent rows (``weight_cells``), every core type's: a
    #: weight write writes each of them (written cells and units count cells; payload bytes count weights; wear per cell).
    cells_per_weight: int = 1
    weight_cell_rows: Optional[int] = None
    #: The inputs a run serves (``batch_pipeline_slots``): a batch above it spans several runs, each loading again.
    batch_slots: Optional[int] = None
    #: Whether each load serves the whole batch, whatever a run serves (``group_serves_batch``).
    load_serves_batch: bool = False

    @property
    def inferences_per_period(self) -> Union[int, float]:
        """The inferences a period's writes serve (``batch_rounds``): K, over the batch's runs under the pipeline."""
        return inferences_per_period(self.batch_k, self.batch_slots, self.load_serves_batch)

    @property
    def runs_per_inference(self) -> float:
        """The runs of the program that one inference costs: one without the batch pipeline, else ceil(K / B) / K."""
        return 1.0 if self.batch_slots is None else runs_per_batch(self.batch_k, self.batch_slots) / self.batch_k


def _common(cores: Sequence[Mapping[str, Any]], field: str, default: Any) -> Tuple[Any, Optional[str]]:
    declared = [ct.get(field, default) for ct in cores]
    values = set(declared)
    if len(values) > 1:
        return default, (f"the core types declare {field} {declared}: the chip states no one value, so its write "
                         "terms are priced per core type (write_technology.py)")
    return (values.pop() if values else default), None


def write_policy_of(platform: Mapping[str, Any]) -> Optional[WritePolicy]:
    """The declared write policy, or None when no ``inference_batch_K`` is declared."""
    batch, required = platform.get("inference_batch_K"), platform.get("min_inference_rate_hz")
    if batch is None:
        if required is not None:
            raise WriteLawError("min_inference_rate_hz is declared without inference_batch_K: the rate a chip sustains "
                                "counts a batch's weight writes, so it is judged at a declared batch")
        return None
    overlap = dict(platform.get("write_overlap") or {})
    mode = str(overlap.get("mode", "serial"))
    if mode not in WRITE_OVERLAP_MODES:
        raise WriteLawError(f"write_overlap.mode {mode!r} is not one of {WRITE_OVERLAP_MODES}")
    cores = [dict(ct) for ct in platform.get("cores") or ()]
    granularity, mixed = _common(cores, "write_granularity", None)
    units, mixed_units = _common(cores, "write_units_in_parallel", 1)
    (cells, mix_c), (rows, mix_r) = _common(cores, CELLS_PER_WEIGHT, 1), _common(cores, WEIGHT_CELL_ROWS, None)
    rate = platform.get("inference_rate_hz")
    floor = platform.get("min_lifetime_hours")
    capacity = core_capacity_of(platform)
    operand = next((dict(ct["operand"]) for ct in cores if ct.get("operand") is not None), None)
    return WritePolicy(
        batch_k=natural(batch, "inference_batch_K", error=WriteLawError),
        overlap_mode=mode,
        shadow_capacity_fraction=float(overlap.get("shadow_capacity_fraction", 0.0)),
        write_ports=natural(platform.get("write_ports", 1), "write_ports", error=WriteLawError),
        write_granularity=granularity,
        write_units_in_parallel=natural(units, "write_units_in_parallel", error=WriteLawError),
        mixed_core_writes=mixed or mixed_units or mix_c or mix_r,
        inference_rate_hz=None if rate is None else float(rate),
        min_lifetime_hours=None if floor is None else float(floor),
        min_inference_rate_hz=None if required is None else float(required),
        core_capacity=None if capacity is None else tuple(sorted(capacity.items())),
        physical_cores=sum(int(ct.get("count", 1)) for ct in cores) if cores else None,
        producer_write_source=None if operand is None else str(operand.get("write_source", "host")),
        payload_bits=None if operand is None else int(operand["payload_bits"]),
        core_technologies=wt.core_technologies(platform),
        cells_per_weight=natural(cells, CELLS_PER_WEIGHT, error=WriteLawError), weight_cell_rows=rows,
        batch_slots=declared_slots(platform), load_serves_batch=serves_batch(platform),
    )
