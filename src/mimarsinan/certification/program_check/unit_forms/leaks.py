"""The program conditions of a declared membrane leak (Theorem 1 with a leak).

The leak maps the integer membrane into itself, so every threshold is an integer and every starting membrane lies on the
half units (H8, beside the integral weights and biases). A split fan-in adds its partial sums before the leak, because
H6 holds each neuron's fan-in in one dot product. When in a step the leak acts, and that no window starts from another
one's membrane, are properties of the executors (the ``membrane leak`` clause)."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from mimarsinan.certification.program_check.declaration import CheckDeclaration
from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.mapping.support.neuron_thresholds import neuron_thresholds


def check_leak_lattice(programs: Mapping[str, ProgramView], decl: CheckDeclaration, h8: ConditionResult) -> None:
    """Every core of both programs starts and fires on the lattice the declared leak acts on."""
    if decl.leak is None:
        return
    for label, view in programs.items():
        for unit in view.units:
            for h, cv in enumerate(unit.cores):
                if not cv.placements:
                    continue
                theta = neuron_thresholds(cv.core.threshold, cv.used_neurons, int(cv.core.neurons_per_core))
                start = 2.0 * float(decl.membrane_init) * theta
                h8.checked += 1
                if not (np.array_equal(theta, np.round(theta)) and np.array_equal(start, np.round(start))):
                    h8.add(Violation("H8", "leak_lattice", f"{label} unit {unit.index} core {h}",
                                     f"a threshold or a starting membrane ({decl.membrane_init} of the threshold) is "
                                     f"off the integer lattice, on which {decl.leak.tag()} is defined"))
