"""The leak and the per-event cores a randomized instance declares on both of its programs."""

from __future__ import annotations

import random
from typing import Any, Dict, Mapping, Optional, Tuple

from mimarsinan.certification.randomized.instance import ODIN_LIF
from mimarsinan.chip_simulation.membrane_leak import (
    MEMBRANE_LEAK_AMOUNT_KEY, MEMBRANE_LEAK_KEY, NO_LEAK, MembraneLeak,
)

#: The amounts a leaking arm draws from: they bind inside the generator's weights and thresholds.
LEAK_AMOUNTS: Tuple[int, int] = (1, 4)


def drawn_leak(form: str, stratum_seed: int) -> Optional[MembraneLeak]:
    """The leak of ``form`` with the amount of this instance's stratum seed (None for no form)."""
    if form == NO_LEAK:
        return None
    return MembraneLeak(form, random.Random(f"leak:{int(stratum_seed)}").randint(*LEAK_AMOUNTS))


def leaking_config(config: Mapping[str, Any], leak: Optional[MembraneLeak]) -> Dict[str, Any]:
    """``config`` with the declared leak's keys."""
    held = {} if leak is None else {MEMBRANE_LEAK_KEY: leak.form, MEMBRANE_LEAK_AMOUNT_KEY: leak.amount}
    return {**config, **held}


def per_event_config(semantics: str) -> Dict[str, Any]:
    """Streamed LIF on per-event cores: a zero reset, and an unbounded membrane or ODIN's 8-bit unsigned one."""
    register = {"membrane_arithmetic": "saturating_unsigned", "membrane_bits": 8} if semantics == ODIN_LIF else {}
    return {"spiking_family": "lif", "spiking_variant": "streamed", "spiking_mode": "lif",
            "firing_granularity": "per_event", "firing_mode": "Novena", **register}
