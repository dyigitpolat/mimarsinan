"""``EventUpdate``: one step of a per-event core as a fixed sequence of operations.

    visits                 how often the fold visits each axon slot: the most events an image has on it
    axon, once per slot    one event of the slot for every neuron and image that still has one, ``visits`` times
    bias                   the always-on tail event
    end                    the leak, once, then the ceiling of the count currency

``lif_serial_fold`` calls them in this order whatever the events are: only ``axon`` turns a value into a Python number,
the number of its visits. A visit applies one block of elementwise operations, so a neuron of an image is computed from
its own membrane, weight, events and threshold and from that number alone. A visit without an own event (an image whose
events on the slot are used up, a neuron of weight zero) adds zero, and zero changes nothing below the threshold: every
fire leaves zero (the hard-zero reset ``require_serial_law`` demands), and the window starts below the threshold
(``guards``). The static verification runs these operations on source names (``certification/program_check/source_run``)
and enumerates them (``certification/program_check/kernels/event_update``)."""

from __future__ import annotations

from typing import Optional, Protocol

import torch

from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.models.nn.lif_kernels import (
    CHIP_LATTICE_SCALE,
    enforce_membrane_rails,
    in_measurement_plane,
    lif_fire_and_reset,
    snap_membrane_to_lattice,
)
from mimarsinan.models.spiking.membrane_leak import apply_membrane_leak
from mimarsinan.models.spiking.serial.refusals import (
    EmissionBoundExceededError,
    SerialFoldUnsupportedError,
    count_ceiling,
)


def serial_lattice_scale(soma_law: SomaLaw, *, integer_lattice: bool) -> Optional[float]:
    """[U-DOOR] The scale of the exact arithmetic lattice the fold snaps the membrane onto (inside the measurement
    plane): a saturating register's own LSB (``SomaLaw.membrane_lattice_quantum``); else, when the program's weights sit
    on the integer chip lattice (the Weight Quantization step, ``integer_lattice``), that lattice
    (``CHIP_LATTICE_SCALE``, the one the per-cycle policy and the NF's lattice node snap onto); else none (a float
    program's membrane is continuous).

    Without the program lattice, the unbounded accumulator's twins decided a true threshold tie differently: the NF
    slot folds ``W * theta_int`` with float dust, the deployed core the integer weights themselves.
    """
    quantum = soma_law.membrane_lattice_quantum
    if quantum is not None:
        return 1.0 / float(quantum)
    return CHIP_LATTICE_SCALE if integer_lattice else None


def require_event_counts(events: torch.Tensor) -> None:
    """Events cross the executor seam as PER-SLOT COUNTS, never a raw order.

    Adjacency is count-changing (§2.3), so an arbitrary arrival sequence has
    to be normalized by ``mapping.platform.events.event_order`` before it reaches a
    kernel. A fractional or negative entry is not a multiplicity at all — it
    is a rate or a sign error, and folding it would silently invent physics.
    """
    if not bool(torch.all(events >= 0)):
        raise SerialFoldUnsupportedError(
            "lif_serial_fold requires NON-NEGATIVE event multiplicities per "
            "slot; a negative entry is a sign folded into the wire instead of "
            "the weight."
        )
    if not torch.equal(events, torch.round(events)):
        raise SerialFoldUnsupportedError(
            "lif_serial_fold requires INTEGER event multiplicities per slot; "
            "a fractional entry is a RATE, and the per-event law has no "
            "fractional occurrence to fold. Normalize the stream through "
            "mapping.platform.events.event_order first."
        )


def require_carried_counts(counts: torch.Tensor, soma_law: SomaLaw) -> None:
    """Refuse a step in which a neuron spikes more often than the count currency holds."""
    ceiling = count_ceiling(soma_law)
    if counts.numel() and float(counts.max()) > ceiling:
        raise EmissionBoundExceededError(
            f"a neuron emitted {int(counts.max())} spikes in ONE cycle, above "
            f"the count-currency ceiling {ceiling} of a chip declaring "
            f"membrane_bits={soma_law.membrane_bits}: the wire, the records "
            f"and the exported image all carry a count that no longer fits. "
            f"This is refused, NEVER clamped — a clamp would report a number "
            f"the deployment cannot produce. Lower the fan-in, raise theta "
            f"(plan §2.2's propagated emission bound), or deploy a chip that "
            f"declares a wider register."
        )


class StepOperations(Protocol):
    """What ``lif_serial_fold`` calls in one step: ``EventUpdate``, or the stand-in of a run on source names."""

    def visits(self, events: torch.Tensor) -> torch.Tensor: ...

    def axon(self, memb: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, events: torch.Tensor,
             visits: torch.Tensor) -> None: ...

    def bias(self, memb: torch.Tensor, counts: torch.Tensor, bias: torch.Tensor) -> None: ...

    def end(self, memb: torch.Tensor, counts: torch.Tensor) -> None: ...


class EventUpdate:
    """The operations of one step under ``soma_law`` at ``threshold``, on membranes and counts ``(B, *lead, N)``."""

    def __init__(self, soma_law: SomaLaw, threshold: torch.Tensor, *, integer_lattice: bool = False) -> None:
        self.soma_law, self.threshold = soma_law, threshold
        self.bounds = soma_law.membrane_bounds
        self.lattice_scale = serial_lattice_scale(soma_law, integer_lattice=integer_lattice)

    def visits(self, events: torch.Tensor) -> torch.Tensor:
        """Per slot of ``events`` ``(B, *lead, A)`` the most events one image has on it, on the host: ONE host sync
        for the whole step."""
        require_event_counts(events)
        if not events.numel():
            return torch.zeros(events.shape[-1], dtype=torch.int64)
        return events.amax(dim=tuple(range(events.dim() - 1))).to(device="cpu", dtype=torch.int64)

    def axon(self, memb: torch.Tensor, counts: torch.Tensor, weight: torch.Tensor, events: torch.Tensor,
             visits: torch.Tensor) -> None:
        """The events of one slot, adjacent: ``weight`` ``(*lead, N)`` and ``events`` ``(B, *lead, 1)`` of the slot."""
        for occurrence in range(int(visits)):
            self._event(memb, counts, weight * (events > occurrence).to(memb.dtype))

    def bias(self, memb: torch.Tensor, counts: torch.Tensor, bias: torch.Tensor) -> None:
        """The always-on (parameter-encoded) bias row at the TAIL of the canonical order (``SomaLaw.bias_slot``); it
        arrives exactly once."""
        self._event(memb, counts, bias)

    def end(self, memb: torch.Tensor, counts: torch.Tensor) -> None:
        """The leak on the membrane the last event left, and the refusal of a count that the wire cannot carry."""
        leak = self.soma_law.leak
        if leak is not None:
            apply_membrane_leak(memb, leak)
        require_carried_counts(counts, self.soma_law)

    def _event(self, memb: torch.Tensor, counts: torch.Tensor, delta: torch.Tensor) -> None:
        """One event occurrence: charge, saturate, snap, compare, reset, count."""
        memb += delta
        if self.bounds is not None:
            if self.soma_law.asserts_no_saturation:
                enforce_membrane_rails(memb, self.bounds)
            memb.clamp_(self.bounds[0], self.bounds[1])
        if self.lattice_scale is not None and in_measurement_plane():
            snap_membrane_to_lattice(memb, self.lattice_scale)
        counts += lif_fire_and_reset(
            memb, self.threshold,
            thresholding_mode=self.soma_law.thresholding_mode,
            firing_mode=self.soma_law.firing_mode,
            output_dtype=memb.dtype,
        )
