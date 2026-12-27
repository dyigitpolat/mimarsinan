"""The chip area terms of an absolute pricing."""

from __future__ import annotations

from typing import List, Optional, Tuple
from mimarsinan.deployment_record.cost.absolute.context import (
    ABSOLUTE_PRICING as ABSOLUTE_PRICING, PricingContext, external_refusals as external_refusals)
from mimarsinan.deployment_record.cost.absolute.formulas import (
    AREA_COMPONENTS, CHIP_AREA_ADDERS, add_bands, scale_band)
from mimarsinan.deployment_record.cost.absolute.validity import (
    aggregate_scales, footprint_cores, mean_core_note)
from mimarsinan.deployment_record.cost.terms import PricingFlag
from mimarsinan.deployment_record.platform_physics.area_components import fixed_area_refusal
from mimarsinan.deployment_record.platform_physics.area_rule.pricing import rule_area
from mimarsinan.deployment_record.schema.provenance import Band


_M2_TO_MM2 = 1e6


AREA_HEADLINE = "chip_area_mm2"


def _state_area_band(ctx: PricingContext) -> Optional[Band]:
    """State storage = area_per_state_bit × membrane_bits × neurons_physical."""
    if not (ctx.priced("area_per_state_bit") and ctx.priced("membrane_bits")
            and ctx.quantities.has("neurons_physical")):
        return None
    per_bit = ctx.physics.band("area_per_state_bit")
    bits = ctx.physics.band("membrane_bits")
    return scale_band(Band(per_bit.low * bits.low, per_bit.nominal * bits.nominal, per_bit.high * bits.high,
                           "area_per_state_bit x membrane_bits"), ctx.quantities.get("neurons_physical").value
                      * _M2_TO_MM2, "area_per_state_bit x membrane_bits x neurons_physical")


def _aggregate_footprint(ctx: PricingContext) -> Optional[Tuple[Band, bool]]:
    """[E190] (the per-core footprint over the declared cores, whether it was scaled), or None
    with the area refused by name outside the footprint's validity."""
    value = ctx.physics.band("area_per_core_total")
    cores = ctx.quantities.get("cores_physical").value
    inside = (scale_band(value, cores * _M2_TO_MM2, "area_per_core_total x cores_physical"), False)
    if ctx.geometry is None:
        return inside
    bits = ctx.quantities.get("weight_bits").value if ctx.quantities.has("weight_bits") else None
    scales, reason = aggregate_scales(ctx.physics, ctx.geometry, None if bits is None else int(bits))
    if scales is None:
        ctx.refuse(AREA_HEADLINE, f"area_per_core_total lies outside its validity: {reason}")
        return None
    if all(scale == 1.0 for scale in scales):
        return inside
    cells = footprint_cores(ctx.geometry, scales)
    return scale_band(value, cells * _M2_TO_MM2,
                      "area_per_core_total x cores_physical, scaled by core cells (declared scaling rule)"), True


def price_area(ctx: PricingContext, readout_bits: Optional[int] = None) -> Tuple[PricingFlag, ...]:
    """Chip area, with the flags it names: [U-AREA] a description's ``area_rule`` block prices its core grid and outside
    part by the rule (``area_rule.pricing``, its kinds at ``readout_bits``); else the published per-core footprint if
    there is one, else components; the adders and, for declared parts, R5's outside part on every path."""
    components: List[Band] = []
    evidence: List[str] = []
    unpriced: List[str] = []
    rule = rule_area(ctx.physics, ctx.quantities, ctx.geometry, readout_bits)
    flags = () if rule is None else tuple(PricingFlag(AREA_HEADLINE, f.kind, f.reason, f.value) for f in rule.flags)
    if rule is not None and rule.refusal is not None:
        ctx.refuse(AREA_HEADLINE, rule.refusal)
        return flags
    if rule is not None and rule.band is not None:
        components.append(Band(*rule.band, rule.basis))
        evidence.append(rule.basis)
    elif ctx.priced("area_per_core_total"):
        if not ctx.quantities.has("cores_physical"):
            ctx.refuse(AREA_HEADLINE, "area_per_core_total is declared but the "
                                      "cores_physical census is absent")
            return flags
        footprint = _aggregate_footprint(ctx)
        if footprint is None:
            return flags
        band, scaled = footprint
        components.append(band)
        evidence.append(f"cores: area_per_core_total [{ctx.physics.band('area_per_core_total').basis}]"
                        + (" scaled by core cells (declared scaling rule)" if scaled else "")
                        + mean_core_note(ctx.physics, ctx.geometry))
    elif ctx.priced("area_per_cell"):
        bands, notes, missing = ctx.component_bands(AREA_COMPONENTS, _M2_TO_MM2)
        blocked = [ctx.blocked[c] for c, _f, _l in AREA_COMPONENTS if c in ctx.blocked]
        if blocked:  # [E-5] a converter the run's resolution leaves unstated
            ctx.refuse(AREA_HEADLINE, blocked[0])
            return flags
        if not bands:
            ctx.refuse(AREA_HEADLINE, "area_per_cell is declared but the "
                                      "cells_physical census is absent")
            return flags
        state = _state_area_band(ctx)
        if state is not None:
            bands.append(state)
        components.extend(bands)
        evidence.extend(notes)
        unpriced.extend(missing)
    else:
        ctx.refuse(AREA_HEADLINE, "no compute-area source is declared: the target "
                                  "declares neither area_per_core_total nor "
                                  "area_per_cell")
        return flags
    # Beside the footprint on either path, and named unpriced where a census shows the work.
    bands, notes, missing = ctx.component_bands(CHIP_AREA_ADDERS, _M2_TO_MM2)
    blocked = [ctx.blocked[c] for c, _f, _l in CHIP_AREA_ADDERS if c in ctx.blocked]
    if blocked:  # [U-F4] a declared component whose area the target never stated
        ctx.refuse(AREA_HEADLINE, blocked[0])
        return flags
    components.extend(bands)
    evidence.extend(notes)
    unpriced.extend(missing)
    if rule is None or rule.declared_parts:  # [U-A] the outside part beside the grid: R5's, for declared parts
        if refused := fixed_area_refusal(ctx.physics):  # [U-A] the chip components' sum, else a sourced scalar
            ctx.refuse(AREA_HEADLINE, refused)
            return flags
        value = ctx.physics.band("area_global_fixed")
        components.append(scale_band(value, _M2_TO_MM2, "area_global_fixed"))
        evidence.append(f"global: area_global_fixed [{value.basis}]")
    source = "; ".join(evidence) + (rule.basis if rule is not None and rule.band is None else "")
    if unpriced:
        source += f"; unpriced: {', '.join(unpriced)}"
    ctx.term(AREA_HEADLINE, "mm^2", add_bands(components, source), source)
    return flags
