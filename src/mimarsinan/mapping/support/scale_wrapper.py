"""Peel what emission puts around a host op's module: a ``ScaleNormalizingWrapper`` and the grid of a ``GriddedHostOp``.

Its own module so a measurement helper can unwrap without importing the gates
that report the measurement.
"""

from __future__ import annotations

from typing import Any

_WRAPPERS = ("ScaleNormalizingWrapper", "GriddedHostOp")


def is_scale_wrapper(module) -> bool:
    """Whether ``module`` is one of emission's wrappers around a host op's payload (its scales, its output grid)."""
    return type(module).__name__ in _WRAPPERS and hasattr(module, "module")


def unwrap_scale_wrapper(module: Any) -> Any:
    """Peel every wrapper to reach the op module it wraps."""
    while is_scale_wrapper(module):
        module = module.module
    return module
