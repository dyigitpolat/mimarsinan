"""How many events an axon of a per-event core can deliver in one step, bounded for every input by the program.

An encoded or published train holds one spike a step at most (the ``reencode`` enumeration), and an always-on row
delivers one event. The spikes of a neuron in a step follow from its plan: a spike leaves the membrane at zero, so each
one uses up a threshold of positive charge that arrived after the spike before it. The first spike of a step may also
use the membrane below the threshold that the last step left. So a step of positive charge ``P`` at threshold ``theta``
makes at most ``ceil(P / theta)`` spikes, and the count ceiling, past which the executor refuses the run, bounds them
too. A saturating register and a leak only take charge away."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from mimarsinan.certification.program_check.view import K_CORE, K_INPUT, K_OFF, CoreView, ProgramView
from mimarsinan.mapping.latency.core_graph import topological_order
from mimarsinan.mapping.packing.executed_reads import REPLAYED
from mimarsinan.mapping.support.neuron_thresholds import neuron_thresholds
from mimarsinan.mapping.support.value_layouts import placement_value


def most_events(programs: Iterable[Tuple[ProgramView, Mapping[int, List[Any]]]], ceiling: int) -> Optional[int]:
    """The most events any axon of the programs (each its view and its slice deliveries) delivers in one step, None
    where a unit's cores read each other in a cycle."""
    most = 0.0
    for view, deliveries in programs:
        spikes: Dict[int, np.ndarray] = {node: np.full(max(p.col0 + p.cols for p in placed), float(ceiling))
                                         for node, placed in view.placements.items()}
        for unit in view.units:
            try:
                order = topological_order([sorted(set(cv.aux[cv.kinds == K_CORE].tolist())) for cv in unit.cores])
            except ValueError:
                return None
            replayed = np.array([d.kind == REPLAYED for d in deliveries[unit.index]], dtype=bool)
            for h in order:
                cv = unit.cores[h]
                events = _row_events(cv, replayed, spikes, ceiling)
                most = max(most, float(events.max(initial=0.0)))
                fires = _core_spikes(cv, events, ceiling)
                for p in cv.placements:
                    spikes[p.node][p.col0:p.col0 + p.cols] = fires[p.neuron_offset:p.neuron_offset + p.cols]
    return int(most)


def _row_events(cv: CoreView, replayed: np.ndarray, spikes: Mapping[int, np.ndarray], ceiling: int) -> np.ndarray:
    """The most events each used row of a core delivers in a step: a core's row and a replayed one its neuron's."""
    out = np.where(cv.kinds == K_OFF, 0.0, 1.0)
    counted = cv.kinds == K_CORE
    counted[cv.kinds == K_INPUT] = replayed[cv.aux[cv.kinds == K_INPUT]]
    nodes, index = (cv.codes >> 32) - 16, cv.codes & 0xFFFFFFFF
    for node in np.unique(nodes[counted]).tolist():
        at = counted & (nodes == node)
        held = spikes.get(int(node))
        out[at] = ceiling if held is None else held[index[at]]
    return out


def _core_spikes(cv: CoreView, events: np.ndarray, ceiling: int) -> np.ndarray:
    """The most spikes of each used neuron of a core in a step whose rows deliver ``events``."""
    weights = np.asarray(cv.weights(), dtype=np.float64)[:cv.used_axons, :cv.used_neurons]
    bias = placement_value(cv.core, "hardware_bias", 0, cv.used_neurons)
    charge = events @ np.maximum(weights, 0.0)
    charge += 0.0 if bias is None else np.maximum(np.asarray(bias, dtype=np.float64), 0.0)
    theta = np.asarray(neuron_thresholds(cv.core.threshold, cv.used_neurons, int(cv.core.neurons_per_core)),
                       dtype=np.float64)
    fires = np.ceil(charge / np.where(theta > 0, theta, 1.0))
    return np.where(theta > 0, np.minimum(fires, float(ceiling)), float(ceiling))
