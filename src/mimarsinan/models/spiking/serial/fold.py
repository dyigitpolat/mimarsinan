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

from typing import Optional

import torch

from mimarsinan.chip_simulation.names_seam import armed_names_run
from mimarsinan.chip_simulation.soma_law import BIAS_SLOT_TAIL, SomaLaw
from mimarsinan.mapping.platform.events.event_order import canonical_slot_order
from mimarsinan.models.spiking.serial.event_update import (
    EventUpdate as EventUpdate,
    StepOperations,
    require_event_counts as require_event_counts,
    serial_lattice_scale as serial_lattice_scale,
)
from mimarsinan.models.spiking.serial.refusals import (
    SerialFoldUnsupportedError,
    SerialResetLawError,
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

    The step is a fixed sequence of operations (``event_update.EventUpdate``):
    this loop reads no value, so it calls the same operations in the same order
    for every input, and an event order question is answered by the loop alone.

    A masked add carries the occurrence: lanes with ``e[a] <= k`` receive a
    ZERO-magnitude event, which is a no-op for the compare too because every
    fire-path leaves ``m < theta`` (the hard-zero reset the point is REQUIRED
    to declare) and the window starts at ``0 <= V0*theta < theta`` (§1.2).
    That is the row-pair lemma; ``require_serial_law`` and the executor-seam
    guard enforce both of its preconditions, which is what lets one vectorized
    pass be the serial fold.
    """
    require_serial_law(soma_law)
    n_slots = int(weight.shape[-1])
    if int(events.shape[-1]) != n_slots:
        raise SerialFoldUnsupportedError(
            f"event slot count {int(events.shape[-1])} does not match the "
            f"weight's {n_slots} slots: the wire and the core disagree about "
            f"the canonical slot order."
        )
    update: StepOperations = EventUpdate(soma_law, threshold, integer_lattice=integer_lattice)
    names = armed_names_run()
    if names is not None:
        update = names.event_update(update)
    counts = torch.zeros_like(memb)
    visits = update.visits(events).unbind()
    columns, multiplicities = weight.unbind(-1), events.unsqueeze(-2).unbind(-1)
    for slot in canonical_slot_order(n_slots):
        update.axon(memb, counts, columns[slot], multiplicities[slot], visits[slot])
    if hw_bias is not None:
        update.bias(memb, counts, hw_bias)
    update.end(memb, counts)
    if output_dtype is not None and output_dtype != counts.dtype:
        return counts.to(output_dtype)
    return counts
