"""The cross-key rules of a declared membrane leak."""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Tuple

from mimarsinan.chip_simulation.membrane_leak import (
    LEAK_FORMS,
    MAX_LEAK_AMOUNT,
    MEMBRANE_LEAK_AMOUNT_KEY,
    MEMBRANE_LEAK_KEY,
    leak_refusal_reason,
    resolved_membrane_leak,
    resolved_membrane_leak_amount,
    runs_leak,
)
from mimarsinan.chip_simulation.soma_axes import resolved_firing_granularity
from mimarsinan.chip_simulation.window_firing import derived_window_firing, window_firing_declaration

#: The executor every pipeline run adapts its network through.
_TRAINING = "training"


def leak_violations(cfg: Mapping[str, Any], *, float_weights: bool) -> Iterator[Tuple[str, str]]:
    """Every ``(offending key, message)`` of the declared leak (none where the config declares none)."""
    form, amount = resolved_membrane_leak(cfg), resolved_membrane_leak_amount(cfg)
    if form not in LEAK_FORMS:
        if amount:
            yield MEMBRANE_LEAK_AMOUNT_KEY, (
                f"{MEMBRANE_LEAK_AMOUNT_KEY}={amount} is declared without a leak: declare {MEMBRANE_LEAK_KEY} as one "
                f"of {list(LEAK_FORMS)}, or remove the amount.")
        return
    if not 1 <= amount <= MAX_LEAK_AMOUNT[form]:
        yield MEMBRANE_LEAK_AMOUNT_KEY, (
            f"{MEMBRANE_LEAK_KEY}={form!r} needs {MEMBRANE_LEAK_AMOUNT_KEY} in [1, {MAX_LEAK_AMOUNT[form]}], got "
            f"{cfg.get(MEMBRANE_LEAK_AMOUNT_KEY)!r}.")
    window = window_firing_declaration(cfg)
    reason = leak_refusal_reason(cfg, derived_window_firing(cfg) if window is None else str(window))
    if reason is not None:
        yield MEMBRANE_LEAK_KEY, f"{MEMBRANE_LEAK_KEY}={form!r} is refused: {reason}."
        return
    if float_weights:
        yield MEMBRANE_LEAK_KEY, (
            f"{MEMBRANE_LEAK_KEY}={form!r} is refused with float weights (pipeline_mode 'vanilla' or "
            f"weight_quantization false): the leak is an integer law of the chip's units, and a float membrane has "
            f"none. Declare weight quantization (weight_bits on the platform), or drop the leak.")
    granularity = resolved_firing_granularity(cfg)
    if not runs_leak(_TRAINING, granularity, form):
        yield MEMBRANE_LEAK_KEY, (
            f"{MEMBRANE_LEAK_KEY}={form!r} is refused in a pipeline run: the run adapts its network through the "
            f"training forward, whose neurons integrate without a leak, so the deployed program would compute another "
            f"function than the trained network. A leak is declared for a program of integer weights built from its "
            f"mapping (the randomized certification, the ODIN export).")
