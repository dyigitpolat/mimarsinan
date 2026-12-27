"""Crossbar occupancy of one deployed program — the IMC resource ledger."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Set

from mimarsinan.mapping.ir.lane_law import operand_axons
from mimarsinan.transformations.quantization_bounds import CORE_WEIGHT_BITS

UTILIZATION_RECORD_FILENAME = "crossbar_utilization.json"


def distinct_weight_cells(ir_graph: Any) -> int:
    """The cells that hold the network's weights once, whatever the copies a mapping makes: a shared bank's rows by the
    outputs its cores read, an owned core's matrix. A fused add's operand rows, a core of no network layer (a pool
    lane's) and a bank written per inference hold no weight; a bias counts where it is a row of the matrix."""
    written = getattr(ir_graph, "dynamic_bank_bindings", None) or {}
    owned, rows = 0, {}  # type: ignore[var-annotated]
    outputs: Dict[int, Set[int]] = {}
    for core in ir_graph.get_neural_cores():
        if core.perceptron_index is None or core.weight_bank_id in written:
            continue
        matrix = core.get_core_matrix(ir_graph) if core.weight_bank_id is None else None
        if matrix is not None:
            owned += (int(matrix.shape[0]) - operand_axons(core)) * int(matrix.shape[1])
            continue
        bank = int(core.weight_bank_id)
        shape = ir_graph.weight_banks[bank].core_matrix.shape
        rows[bank] = int(shape[0]) - operand_axons(core)
        outputs.setdefault(bank, set()).update(range(*(core.weight_row_slice or (0, int(shape[1])))))
    return owned + sum(rows[bank] * len(read) for bank, read in outputs.items())


def _ratio(used: int, total: int) -> float:
    return (used / total) if total else 0.0


@dataclass(frozen=True)
class CoreOccupancy:
    """One allocated crossbar: physical geometry vs the rows/columns actually used.

    On an IMC substrate a row/column is reclaimed only when eliminated whole, so
    ``*_used`` is the reclaimable-structure measure that ``*_physical`` bounds.
    """

    axons_used: int
    axons_physical: int
    neurons_used: int
    neurons_physical: int
    unusable_space: int
    #: The physical cores this crossbar occupies: a fused core counts its members (``fused_component_axons``).
    tiles: int = 1
    #: Physical rows per logical axon slot (``platform.physical_row_expansion``).
    #: 1 on a substrate whose cell stores its own weight sign — the framework
    #: default, under which every ``*_expanded`` figure equals its logical twin.
    sign_expansion: int = 1

    def __post_init__(self) -> None:
        if int(self.sign_expansion) < 1:
            raise ValueError(
                f"sign_expansion is a physical row multiplier and must be >= 1, "
                f"got {self.sign_expansion}")

    @property
    def cells_physical(self) -> int:
        return self.axons_physical * self.neurons_physical

    @property
    def rows_physical(self) -> int:
        """Crossbar ROWS the declared substrate spends on ``axons_physical``."""
        return self.axons_physical * int(self.sign_expansion)

    @property
    def cells_physical_expanded(self) -> int:
        """The substrate-cost twin of ``cells_physical``; equal to it by default."""
        return self.rows_physical * self.neurons_physical

    @property
    def cells_used(self) -> int:
        return self.axons_used * self.neurons_used

    @property
    def occupancy(self) -> float:
        return _ratio(self.cells_used, self.cells_physical)

    @classmethod
    def from_hard_core(cls, core: Any, *, sign_expansion: int = 1) -> "CoreOccupancy":
        """Read a ``HardCore``: used = geometry minus the capacity still available. [W08] A fused add's operand rows
        (zero crossbar weights) are the lane's operand port, priced as lane work: they are no used axon, cell, MAC
        or programming byte here (the packed program still places them on axons; the output stage names that).
        ``sign_expansion`` is the physical rows per logical axon slot of the core's substrate (1 by default)."""
        axons = int(getattr(core, "axons_per_core", 0) or 0)
        neurons = int(getattr(core, "neurons_per_core", 0) or 0)
        return cls(
            axons_used=axons - int(getattr(core, "available_axons", 0) or 0) - operand_axons(core),
            axons_physical=axons,
            neurons_used=neurons - int(getattr(core, "available_neurons", 0) or 0),
            neurons_physical=neurons,
            unusable_space=int(getattr(core, "unusable_space", 0) or 0),
            tiles=len(getattr(core, "fused_component_axons", None) or ()) or 1,
            sign_expansion=int(sign_expansion),
        )


@dataclass(frozen=True)
class CrossbarUtilizationReport:
    """Allocated crossbars and how full they are, for one deployed program.

    ``macs`` counts one multiply-accumulate per programmed cell per forward;
    ``programming_bits`` (cells x weight bits) is the write-cost energy proxy and
    is None when the platform does not declare a weight width.
    """

    cores: tuple[CoreOccupancy, ...]
    weight_bits: int | None
    #: [WI-5g] each core's own type width, when the chip's core types declare theirs (None otherwise).
    core_widths: tuple[int, ...] | None = None
    #: ``distinct_weight_cells`` of the deployed graph where the run asks for it (``weight_cell_census``).
    distinct_weight_cells: int | None = None

    @classmethod
    def from_hard_cores(
        cls, cores: Iterable[Any], *, weight_bits: int | None = None,
        sign_expansion: int = 1,
    ) -> "CrossbarUtilizationReport":
        cores = list(cores)
        widths = [getattr(c, CORE_WEIGHT_BITS, None) for c in cores]
        return cls(
            cores=tuple(
                CoreOccupancy.from_hard_core(c, sign_expansion=sign_expansion)
                for c in cores
            ),
            weight_bits=None if weight_bits is None else int(weight_bits),
            core_widths=tuple(int(w) for w in widths if w is not None) if widths and None not in widths else None,
        )

    @classmethod
    def from_hybrid_mapping(
        cls, hybrid_mapping: Any, *, weight_bits: int | None = None,
        sign_expansion: int = 1,
    ) -> "CrossbarUtilizationReport":
        """Aggregate every neural stage's packed cores across the whole program."""
        cores: list[Any] = []
        for stage in getattr(hybrid_mapping, "stages", ()):
            hcm = getattr(stage, "hard_core_mapping", None)
            if hcm is not None:
                cores.extend(hcm.cores)
        return cls.from_hard_cores(
            cores, weight_bits=weight_bits, sign_expansion=sign_expansion)

    @property
    def cores_allocated(self) -> int:
        """Allocated crossbars (a fused core once): the sealed field."""
        return len(self.cores)

    @property
    def physical_cores(self) -> int:
        """Physical cores (a fused core counts its members): the count the pricing reads."""
        return sum(c.tiles for c in self.cores)

    @property
    def axons_used(self) -> int:
        return sum(c.axons_used for c in self.cores)

    @property
    def axons_physical(self) -> int:
        return sum(c.axons_physical for c in self.cores)

    @property
    def neurons_used(self) -> int:
        return sum(c.neurons_used for c in self.cores)

    @property
    def neurons_physical(self) -> int:
        return sum(c.neurons_physical for c in self.cores)

    @property
    def cells_used(self) -> int:
        return sum(c.cells_used for c in self.cores)

    @property
    def cells_physical(self) -> int:
        return sum(c.cells_physical for c in self.cores)

    @property
    def rows_physical(self) -> int:
        return sum(c.rows_physical for c in self.cores)

    @property
    def cells_physical_expanded(self) -> int:
        """The physical twin the declared sign granularity buys; default-equal.

        Deliberately NOT in ``to_dict()``: the flat record is the sealed
        deployment record's 14-key mirror, and a signed-cell substrate's 2x is a
        substrate-cost multiplier, never a re-reading of ``cells_used``.
        """
        return sum(c.cells_physical_expanded for c in self.cores)

    @property
    def unusable_space(self) -> int:
        return sum(c.unusable_space for c in self.cores)

    @property
    def axon_utilization(self) -> float:
        return _ratio(self.axons_used, self.axons_physical)

    @property
    def neuron_utilization(self) -> float:
        return _ratio(self.neurons_used, self.neurons_physical)

    @property
    def cell_occupancy(self) -> float:
        return _ratio(self.cells_used, self.cells_physical)

    @property
    def macs(self) -> int:
        return self.cells_used

    @property
    def programming_bits(self) -> int | None:
        """The weight cells' bits, ``cells_used * weight_bits`` (on a chip of typed widths each core's cells at its
        own type's width, WI-5g); a per-axon core's sign register is not in it (``SegmentCoreRecord.params_bytes``
        carries the register)."""
        if self.core_widths is not None:  # [WI-5g] each core's cells at its own type's width
            return sum(c.cells_used * w for c, w in zip(self.cores, self.core_widths))
        if self.weight_bits is None:
            return None
        return self.cells_used * self.weight_bits

    def to_dict(self) -> dict[str, Any]:
        """Flat scalar record — one row of the experiment table."""
        census = {} if self.distinct_weight_cells is None else {"distinct_weight_cells": self.distinct_weight_cells}
        return {
            "cores_allocated": self.cores_allocated,
            "axons_used": self.axons_used,
            "axons_physical": self.axons_physical,
            "axon_utilization": self.axon_utilization,
            "neurons_used": self.neurons_used,
            "neurons_physical": self.neurons_physical,
            "neuron_utilization": self.neuron_utilization,
            "cells_used": self.cells_used,
            "cells_physical": self.cells_physical,
            "cell_occupancy": self.cell_occupancy,
            "unusable_space": self.unusable_space,
            "macs": self.macs,
            "weight_bits": self.weight_bits,
            "programming_bits": self.programming_bits,
            **census,
        }


def write_utilization_record(
    report: CrossbarUtilizationReport, run_directory: str
) -> str:
    """Serialize the flat record as JSON into the run directory; returns the path."""
    path = os.path.join(run_directory, UTILIZATION_RECORD_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)
    return path


def summarize_utilization(report: CrossbarUtilizationReport) -> str:
    """One-line run log, mirroring the weight-programming report's shape."""
    bits = "n/a" if report.programming_bits is None else f"{report.programming_bits:.3e}"
    return (
        f"[Crossbar] cores={report.cores_allocated} physical={report.physical_cores} "
        f"axons={report.axons_used}/{report.axons_physical} "
        f"({report.axon_utilization:.3f}) "
        f"neurons={report.neurons_used}/{report.neurons_physical} "
        f"({report.neuron_utilization:.3f}) "
        f"occupancy={report.cell_occupancy:.4f} "
        f"macs={report.macs:.3e} prog_bits={bits}"
    )
