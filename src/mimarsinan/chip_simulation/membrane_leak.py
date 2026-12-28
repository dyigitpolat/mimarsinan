"""The membrane leak of a LIF neuron: its keys, integer forms, the semantics that admit it, the backends that run it.

A leak is a computation parameter. It acts on the integer membrane once per step of the neuron's own window, after the
reset: a relay core whose weight equals its threshold still fires, and a neuron loses nothing before its window starts.
The step's charge is the neuron's whole fan-in (the partial sums of a split fan-in are added first), and every window
starts from the declared reset state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

from mimarsinan.chip_simulation.activation_axes import (
    ANALYTICAL_VARIANT,
    CASCADED_VARIANT,
    LIF_FAMILY,
    QUANTIZED_VARIANT,
    SYNCHRONIZED_VARIANT,
)
from mimarsinan.chip_simulation.activation_semantics import resolve_activation_semantics
from mimarsinan.chip_simulation.core_semantics import is_mvm_core_semantics, resolve_core_semantics
from mimarsinan.chip_simulation.window_firing_axis import INTEGRATE_THEN_EMIT, WINDOW_FIRING_KEY
from mimarsinan.common.refusal import ToolchainRefusal

MEMBRANE_LEAK_KEY = "membrane_leak"
MEMBRANE_LEAK_AMOUNT_KEY = "membrane_leak_amount"
LEAK_KEYS: Tuple[str, ...] = (MEMBRANE_LEAK_KEY, MEMBRANE_LEAK_AMOUNT_KEY)

NO_LEAK = "none"
#: ``u`` becomes ``u - (u >> k)``, the shift rounding down, for ``k`` = the amount.
SHIFT_LEAK = "arithmetic_shift"
#: ``u`` moves the amount towards zero and stops there.
STEP_LEAK = "constant_step"
LEAK_FORMS: Tuple[str, ...] = (SHIFT_LEAK, STEP_LEAK)
MEMBRANE_LEAKS: Tuple[str, ...] = (NO_LEAK, *LEAK_FORMS)

#: The largest amount of each form: a 32-bit membrane is shifted by at most 31 places and stepped by a positive int32.
MAX_LEAK_AMOUNT: Mapping[str, int] = {SHIFT_LEAK: 31, STEP_LEAK: 2 ** 31 - 1}


class MembraneLeakRefusal(ToolchainRefusal, ValueError):
    """A declared leak that the semantics, the backend or the program does not admit, refused by name."""


@dataclass(frozen=True)
class MembraneLeak:
    """One declared leak: its form and its positive integer amount, in units of the membrane's lattice."""

    form: str
    amount: int

    def __post_init__(self) -> None:
        if self.form not in LEAK_FORMS:
            raise MembraneLeakRefusal(f"{MEMBRANE_LEAK_KEY}={self.form!r} is no leak form; the forms: {LEAK_FORMS}")
        if not 1 <= int(self.amount) <= MAX_LEAK_AMOUNT[self.form]:
            raise MembraneLeakRefusal(
                f"{MEMBRANE_LEAK_KEY}={self.form!r} needs {MEMBRANE_LEAK_AMOUNT_KEY} in "
                f"[1, {MAX_LEAK_AMOUNT[self.form]}], got {self.amount!r}")

    def tag(self) -> str:
        return f"leak_{self.form}_{self.amount}"


def resolved_membrane_leak(cfg: Mapping[str, Any]) -> str:
    """The declared form (``none`` where the config is silent)."""
    declared = cfg.get(MEMBRANE_LEAK_KEY)
    return NO_LEAK if declared is None else str(declared)


def resolved_membrane_leak_amount(cfg: Mapping[str, Any]) -> int:
    """The declared amount (0 where the config is silent, or holds no integer: the registry's own error names it)."""
    value = cfg.get(MEMBRANE_LEAK_AMOUNT_KEY)
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


#: Why a semantics keeps no leak. A pass boundary changes the steps at which a window's charge arrives.
_ARRIVAL = ("a leaking membrane keeps a charge that depends on the steps at which the inputs arrive and on the core's "
            "depth inside its pass, and both change with the pass boundaries")
_TTFS_REASONS: Mapping[str, str] = {
    SYNCHRONIZED_VARIANT: f"its spike time depends on the window's total charge, and {_ARRIVAL}",
    CASCADED_VARIANT: "its neuron fires once on a ramp of its arrivals and no executor here leaks that ramp",
    ANALYTICAL_VARIANT: "it evaluates the window's charge in closed form, without membrane steps",
    QUANTIZED_VARIANT: "it evaluates the window's charge in closed form, without membrane steps",
}
_WINDOW_REASON = (f"the neuron integrates its whole window before it emits the window's count, and {_ARRIVAL}. Declare "
                  f"{WINDOW_FIRING_KEY}='fire_while_integrating' or spiking_variant='streamed'")


def leak_refusal_reason(cfg: Mapping[str, Any], window_firing: Optional[str]) -> Optional[str]:
    """Why the point of ``cfg`` admits no leak (its semantics, then its window firing), ``None`` where it admits one.
    An unresolvable semantics axis has its own error and is no refusal here."""
    if is_mvm_core_semantics(resolve_core_semantics(cfg)):
        return "value cores hold no membrane"
    try:
        semantics = resolve_activation_semantics(cfg)
    except ValueError:
        return None
    if semantics.family != LIF_FAMILY:
        return f"spiking_family={semantics.family!r}, spiking_variant={semantics.variant!r}: " + _TTFS_REASONS[
            semantics.variant]
    return f"{WINDOW_FIRING_KEY}={window_firing!r}: {_WINDOW_REASON}" if window_firing == INTEGRATE_THEN_EMIT else None


def legal_membrane_leaks(cfg: Mapping[str, Any]) -> Tuple[str, ...]:
    """The key's legal set at the config's semantics (its window firing is judged by that key's joint table)."""
    return MEMBRANE_LEAKS if leak_refusal_reason(cfg, None) is None else (NO_LEAK,)


def require_leak_admitted(leak: Optional[MembraneLeak], cfg: Mapping[str, Any], window_firing: Optional[str]) -> None:
    """Refuse by name a declared leak at a point that admits none."""
    reason = None if leak is None else leak_refusal_reason(cfg, window_firing)
    if leak is not None and reason is not None:
        raise MembraneLeakRefusal(f"{MEMBRANE_LEAK_KEY}={leak.form!r} is refused: {reason}.")


#: The (firing granularity, form) pairs each backend executes; an unnamed backend executes none. nevresim runs the leak
#: after its per-cycle fire policy; the ODIN crossbar steps an unsigned membrane towards zero at each time reference.
#: The training walk leaks from the integer threshold on that Weight Quantization sets.
_PER_CYCLE, _PER_EVENT = "per_cycle", "per_event"
_EVERY_LEAK = frozenset((granularity, form) for granularity in (_PER_CYCLE, _PER_EVENT) for form in LEAK_FORMS)
BACKEND_LEAKS: Dict[str, FrozenSet[Tuple[str, str]]] = {
    "hcm": _EVERY_LEAK, "unified": _EVERY_LEAK, "hybrid": _EVERY_LEAK, "training": _EVERY_LEAK,
    "nevresim": frozenset((_PER_CYCLE, form) for form in LEAK_FORMS),
    "odin_rtl": frozenset({(_PER_EVENT, STEP_LEAK)}),
}


def runs_leak(backend: str, firing_granularity: str, form: str) -> bool:
    """Whether ``backend`` executes the leak ``form`` under ``firing_granularity``."""
    return form == NO_LEAK or (firing_granularity, form) in BACKEND_LEAKS.get(backend, frozenset())
