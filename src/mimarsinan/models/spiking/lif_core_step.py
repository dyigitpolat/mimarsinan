"""Single LIF cycle: matmul contribution + threshold fire-and-reset, then the declared leak."""

from __future__ import annotations

import torch

from mimarsinan.chip_simulation.membrane_leak import MembraneLeak
from mimarsinan.models.nn.lif_kernels import (
    enforce_membrane_rails,
    lif_fire_and_reset,
    snap_membrane_to_lattice,
)
from mimarsinan.models.spiking.membrane_leak import apply_membrane_leak


def lif_core_integrate(
    memb: torch.Tensor,
    contribution: torch.Tensor,
    *,
    lattice_scale: float | None = None,
    membrane_bounds: tuple[float, float] | None = None,
    membrane_rail_assert: bool = False,
) -> None:
    """The integration half of the LIF cycle, in place: add a precomputed
    contribution, hold the declared register (``membrane_bounds`` clamps,
    ``membrane_rail_assert`` refuses a rail instead) and project onto the chip
    lattice (``lattice_scale``). [U-LIF2 W9] With the fire gate closed, this
    alone is a cycle of integrate then emit's integration window."""
    memb += contribution
    if membrane_bounds is not None:
        if membrane_rail_assert:
            enforce_membrane_rails(memb, membrane_bounds)
        memb.clamp_(membrane_bounds[0], membrane_bounds[1])
    if lattice_scale is not None:
        snap_membrane_to_lattice(memb, lattice_scale)


def lif_core_advance(
    memb: torch.Tensor,
    contribution: torch.Tensor,
    threshold: torch.Tensor,
    *,
    thresholding_mode: str,
    firing_mode: str,
    output_dtype: torch.dtype | None = None,
    lattice_scale: float | None = None,
    membrane_bounds: tuple[float, float] | None = None,
    membrane_rail_assert: bool = False,
    leak: MembraneLeak | None = None,
) -> torch.Tensor:
    """The elementwise LIF cycle: integrate a precomputed contribution, fire,
    reset. Shape-agnostic — the physics shared by every charge layout.
    ``lattice_scale`` projects the membrane onto the exact chip lattice
    before the compare (integer-chip cells; ties must fire on both twins).
    ``membrane_bounds`` is the declared register interval a saturating
    accumulator clamps to on every update; ``None`` (the default point) leaves
    today's unbounded arithmetic bit-identical. ``membrane_rail_assert`` refuses
    a rail instead of clamping onto it, for the law that claims to be the
    unbounded accumulator (``SomaLaw.asserts_no_saturation``). ``leak`` ends the
    cycle, after the reset: ``contribution`` is the neuron's whole fan-in."""
    lif_core_integrate(memb, contribution, lattice_scale=lattice_scale, membrane_bounds=membrane_bounds,
                       membrane_rail_assert=membrane_rail_assert)
    fired = lif_fire_and_reset(
        memb,
        threshold,
        thresholding_mode=thresholding_mode,
        firing_mode=firing_mode,
        output_dtype=output_dtype,
    )
    if leak is not None:
        apply_membrane_leak(memb, leak)
    return fired


def lif_core_contribute_and_fire(
    memb: torch.Tensor,
    weight: torch.Tensor,
    inp: torch.Tensor,
    threshold: torch.Tensor,
    *,
    hw_bias: torch.Tensor | None,
    thresholding_mode: str,
    firing_mode: str,
    output_dtype: torch.dtype | None = None,
    lattice_scale: float | None = None,
    membrane_bounds: tuple[float, float] | None = None,
    membrane_rail_assert: bool = False,
    leak: MembraneLeak | None = None,
) -> torch.Tensor:
    """Integrate inputs into ``memb``, return spike tensor for this cycle."""
    contribution = torch.matmul(weight, inp.T).T
    if hw_bias is not None:
        contribution = contribution + hw_bias
    return lif_core_advance(
        memb,
        contribution,
        threshold,
        thresholding_mode=thresholding_mode,
        firing_mode=firing_mode,
        output_dtype=output_dtype,
        lattice_scale=lattice_scale,
        membrane_bounds=membrane_bounds,
        membrane_rail_assert=membrane_rail_assert,
        leak=leak,
    )
