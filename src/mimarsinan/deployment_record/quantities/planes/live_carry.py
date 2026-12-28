"""The most a program keeps live over its pass boundaries, sized in the run's domain by one rule on every path."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from mimarsinan.deployment_record.quantities.spec import QuantityValue
from mimarsinan.deployment_record.quantities.value_domain import (
    NO_CARRY_WINDOW, ValueDomainCensusError, crossing_elements, declared_buffer_bytes, live_value_bytes,
    names_value_domain)

#: The quantity of a value-domain program's peak live values at the value grid, stated beside a declared buffer.
PEAK_LIVE_VALUES = "carry_peak_live_value_bytes"
#: ``(bytes, what they are)``, or ``(None, why they have no size)``.
LiveSize = Tuple[Optional[int], str]


def peak_live_bytes(carry: Mapping[str, Any], timesteps: Optional[int], platform: Mapping[str, Any]) -> LiveSize:
    """The census's peak: the transfer's size on a spiking program, the live values at the value grid on a value-domain
    one (as ``value_domain.buffer_live_bytes`` sizes a group's). The census buffers every carried value in one size, so
    its bytes count values."""
    peak, carried = int(carry["peak_live_bytes"]), int(carry["carried_bytes"])
    if not names_value_domain(platform) or peak == 0:
        return peak, "live raster bytes"
    if timesteps is None:
        return None, NO_CARRY_WINDOW
    values = peak * crossing_elements(int(carry["boundary_out_bytes"]), timesteps)
    if values == 0 or values % carried:
        raise ValueDomainCensusError(f"{peak} of {carried} carried bytes are live: no whole number of carried values")
    return live_value_bytes(values // carried, platform)


def buffered_live_values(carry: Optional[Mapping[str, Any]], timesteps: Optional[int],
                         platform: Mapping[str, Any]) -> Optional[LiveSize]:
    """``peak_live_bytes`` of a value-domain program on a chip that declares an on-chip carry buffer, None elsewhere;
    without a census (``carry`` None) the program keeps nothing."""
    if not names_value_domain(platform) or declared_buffer_bytes(platform) is None:
        return None
    return (0, "") if carry is None else peak_live_bytes(carry, timesteps, platform)


def state_live_values(values: Dict[str, QuantityValue], live: Optional[LiveSize]) -> Dict[str, str]:
    """State ``live`` (``buffered_live_values``) among a plane's quantities, in place; returns what it withholds."""
    if live is None:
        return {}
    size, what = live
    if size is None:
        return {PEAK_LIVE_VALUES: what}
    values[PEAK_LIVE_VALUES] = QuantityValue(float(size), "static")
    return {}
