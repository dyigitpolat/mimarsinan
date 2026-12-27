"""What the program says each core reads and holds, in source numbers: the static side of the run on source names."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence

import numpy as np

from mimarsinan.certification.program_check.source_run.names import ALWAYS_ON, SourceNames, source_arrays
from mimarsinan.certification.program_check.view import K_CORE, K_INPUT, K_OFF, K_ON, CoreView, UnitView
from mimarsinan.mapping.packing.executed_reads import SliceDelivery
from mimarsinan.mapping.packing.pass_timing import executed_core_latencies
from mimarsinan.mapping.support.neuron_thresholds import neuron_thresholds
from mimarsinan.mapping.support.value_layouts import placement_value


@dataclass
class CoreReading:
    """One core of the program: per used row its source number, its kind and the steps the program delivers it late,
    per used column its neuron's number, and the values its kernel is given."""

    view: CoreView
    rows: np.ndarray
    kinds: np.ndarray
    late: np.ndarray
    columns: np.ndarray

    @property
    def named(self) -> np.ndarray:
        return self.rows > 0

    @property
    def always_on(self) -> np.ndarray:
        return self.kinds == K_ON

    @property
    def silent(self) -> np.ndarray:
        """The rows that read nothing."""
        return self.kinds == K_OFF

    def added(self) -> np.ndarray:
        """What the core adds to each neuron's weighted sum: its hardware bias."""
        held = placement_value(self.view.core, "hardware_bias", 0, self.view.used_neurons)
        return np.zeros(self.view.used_neurons) if held is None else np.asarray(held, dtype=np.float64)

    def threshold(self) -> np.ndarray:
        core = self.view.core
        return neuron_thresholds(core.threshold, self.view.used_neurons, int(core.neurons_per_core))


def unit_readings(unit: UnitView, deliveries: Sequence[SliceDelivery], names: SourceNames, *,
                  timed: bool) -> List[CoreReading]:
    """Per core of ``unit`` its reading. ``timed``: a row of the unit reads its producer core's step
    ``own step + L_core - 1 - L_producer`` at the executed latencies, and a stage row its slice's delivery delay."""
    latencies = executed_core_latencies(unit.stage.hard_core_mapping) if timed else [0] * len(unit.cores)
    out = []
    for h, cv in enumerate(unit.cores):
        late = np.zeros(cv.used_axons, dtype=np.int64)
        if timed:
            for r in np.flatnonzero(cv.kinds == K_CORE).tolist():
                late[r] = int(latencies[h]) - 1 - int(latencies[int(cv.aux[r])])
            for r in np.flatnonzero(cv.kinds == K_INPUT).tolist():
                late[r] = int(deliveries[int(cv.aux[r])].delay)
        out.append(CoreReading(cv, names.of_codes(cv.codes, cv.kinds), cv.kinds, late,
                               names.numbers(np.where(cv.node_of >= 0, cv.node_of, -9), np.maximum(cv.col_of, 0))))
    return out


def output_numbers(program: Any, names: SourceNames) -> "tuple[np.ndarray, np.ndarray]":
    """Per program output its source number and whether it is the always-on axon."""
    nodes, index = source_arrays(program.output_sources)
    return names.numbers(nodes, index), nodes == ALWAYS_ON
