"""``lif_serial_fold``: THE event-serial soma law, defined once (plan §2.2).

Four implementations must agree bit-for-bit — the NF twin, the HCM reference
loop, the HCM packed executor, and (P3+) nevresim and the RTL. This module is
the torch half's single home: both torch executors and the NF decomposition
call THIS function, so a fold-order question has exactly one answer.

    for a in canonical_slot_order(A):        # ascending slots
        repeat e[a] times:                   # occurrences of one slot ADJACENT
            m := sat(m + w[a])               # saturating_unsigned clamps here
            if compare(theta, m): emit; m := 0   # the hard-zero reset, required
    fold the bias event at the declared tail position
    leak m once, after the cycle's last event (the declared leak, if any)
    return the per-neuron COUNT emitted this cycle

The reset is not a parameter here: the row-pair realization of the per-event
law is physical only under ``firing_mode='Novena'`` (see ``require_serial_law``
and ``SomaLaw.required_firing_mode``).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from mimarsinan.chip_simulation.soma_law import BIAS_SLOT_TAIL, SomaLaw
from mimarsinan.mapping.platform.events.event_order import canonical_slot_order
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
    SerialResetLawError,
    count_ceiling,
)


def require_serial_law(soma_law: SomaLaw) -> None:
    """The fold IS the per-event law; a per-cycle point must not reach it."""
    if not soma_law.is_per_event:
        raise SerialFoldUnsupportedError(
            f"lif_serial_fold executes the event-serial soma law, but the "
            f"resolved point declares firing_granularity="
            f"{soma_law.firing_granularity!r}: the per-cycle law integrates "
            f"the whole contribution before ONE compare and is executed by "
            f"LIFCyclePolicy. Dispatch through cycle_neuron_policy."
        )
    if soma_law.firing_mode != soma_law.required_firing_mode:
        raise SerialResetLawError(
            f"the event-serial law requires "
            f"firing_mode={soma_law.required_firing_mode!r} (the hard-zero "
            f"reset) and the point declares {soma_law.firing_mode!r}. The "
            f"row-pair realization folds a zero-magnitude row beside every "
            f"event row, and that row is a no-op ONLY while every fire leaves "
            f"m < theta: the zero reset guarantees it, a subtractive reset "
            f"leaves m >= theta the moment one event carries >= 2*theta. The "
            f"pair is then not a slower per-event law but a DIFFERENT one, "
            f"whose count depends on which rows the vectorized pass masks. "
            f"Deploy firing_mode='Novena', or deploy per_cycle."
        )
    if soma_law.bias_slot != BIAS_SLOT_TAIL:
        raise SerialFoldUnsupportedError(
            f"lif_serial_fold implements bias_slot={BIAS_SLOT_TAIL!r} only; "
            f"the point declares bias_slot={soma_law.bias_slot!r}. A head or "
            f"multi-row bias placement changes the event order and is new "
            f"machinery, not a parameter."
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


def _apply_event(
    memb: torch.Tensor,
    counts: torch.Tensor,
    delta: torch.Tensor,
    threshold: torch.Tensor,
    *,
    soma_law: SomaLaw,
    bounds: Optional[Tuple[float, float]],
    lattice_scale: Optional[float],
) -> None:
    """One event occurrence: charge, saturate, snap, compare, reset, count."""
    memb += delta
    if bounds is not None:
        if soma_law.asserts_no_saturation:
            enforce_membrane_rails(memb, bounds)
        memb.clamp_(bounds[0], bounds[1])
    if lattice_scale is not None and in_measurement_plane():
        snap_membrane_to_lattice(memb, lattice_scale)
    counts += lif_fire_and_reset(
        memb, threshold,
        thresholding_mode=soma_law.thresholding_mode,
        firing_mode=soma_law.firing_mode,
        output_dtype=memb.dtype,
    )


def lif_serial_fold(
    memb: torch.Tensor,
    weight: torch.Tensor,
    events: torch.Tensor,
    threshold: torch.Tensor,
    *,
    soma_law: SomaLaw,
    hw_bias: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = None,
    integer_lattice: bool = False,
) -> torch.Tensor:
    """Fold one cycle's events for every neuron in the layout.

    ``memb``   ``(B, *lead, N)`` — the membrane, updated IN PLACE.
    ``weight`` ``(*lead, N, A)`` — signed logical weight per (neuron, slot).
    ``events`` ``(B, *lead, A)`` — per-slot NON-NEGATIVE INTEGER multiplicities.
    Returns    ``(B, *lead, N)`` — the per-neuron COUNT emitted this cycle.

    ``integer_lattice``: the program's weights sit on the integer chip lattice;
    the membrane snaps onto it inside the measurement plane
    (``serial_lattice_scale``).

    ``lead`` is empty for the per-core reference loop and ``(G,)`` for the
    packed executor's bucket group; the fold is otherwise shape-agnostic, so
    both torch paths execute the SAME arithmetic in the same order. A SHARED
    weight bank (a convolution's cores) passes ``(N, A)`` and lets it broadcast
    across ``lead`` — every core folds the same columns against its OWN
    membrane, which is what a shared bank is.

    A masked add carries the occurrence: lanes with ``e[a] <= k`` receive a
    ZERO-magnitude event, which is a no-op for the compare too because every
    fire-path leaves ``m < theta`` (the hard-zero reset the point is REQUIRED
    to declare) and the window starts at ``0 <= V0*theta < theta`` (§1.2).
    That is the row-pair lemma; ``require_serial_law`` and the executor-seam
    guard enforce both of its preconditions, which is what lets one vectorized
    pass be the serial fold.
    """
    require_serial_law(soma_law)
    require_event_counts(events)
    n_slots = int(weight.shape[-1])
    if int(events.shape[-1]) != n_slots:
        raise SerialFoldUnsupportedError(
            f"event slot count {int(events.shape[-1])} does not match the "
            f"weight's {n_slots} slots: the wire and the core disagree about "
            f"the canonical slot order."
        )
    bounds = soma_law.membrane_bounds
    lattice_scale = serial_lattice_scale(soma_law, integer_lattice=integer_lattice)
    counts = torch.zeros_like(memb)

    # ONE host sync for the whole cycle: the per-slot occurrence depth.
    batch_axes = tuple(range(events.dim() - 1))
    depths = (
        events.amax(dim=batch_axes).to(torch.int64).tolist()
        if events.numel() else [0] * n_slots
    )
    for slot in canonical_slot_order(n_slots):
        depth = int(depths[slot])
        if depth <= 0:
            continue
        slot_weight = weight[..., slot]
        slot_events = events[..., slot].unsqueeze(-1)
        for occurrence in range(depth):
            _apply_event(
                memb, counts,
                slot_weight * (slot_events > occurrence).to(memb.dtype),
                threshold,
                soma_law=soma_law, bounds=bounds, lattice_scale=lattice_scale,
            )
    if hw_bias is not None:
        # The always-on (parameter-encoded) bias row sits at the TAIL of the
        # canonical order (SomaLaw.bias_slot); it arrives exactly once.
        _apply_event(
            memb, counts, hw_bias, threshold,
            soma_law=soma_law, bounds=bounds, lattice_scale=lattice_scale,
        )
    leak = soma_law.leak
    if leak is not None:
        apply_membrane_leak(memb, leak)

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
    if output_dtype is not None and output_dtype != counts.dtype:
        return counts.to(output_dtype)
    return counts
