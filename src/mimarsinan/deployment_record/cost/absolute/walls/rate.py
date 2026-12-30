"""The inference rate a chip sustains at its batch, judged against a required rate (``min_inference_rate_hz``), and the
lifetime at the rate it serves.

One batch of K inferences takes the period's write wall t_rw once and K times t_c, everything else an inference takes
(compute, barriers, the host's work, its link). So the chip sustains r_max(K) = K / (t_rw + K t_c), which the priced
latency at K already states (its inverse). A required rate r is met from the batch K_r = r t_rw / (1 - r t_c) on, and by
no batch where r t_c >= 1. Under the batch pipeline a run of B inputs loads the weights again, so a batch above B
sustains no more.

A design that misses the required rate at its batch is ``inadmissible`` by the name ``rate_admissible``, beside the
endurance verdict, which stays as it was: at the declared ``inference_rate_hz``. A chip that sustains less than the
required rate also wears slower, so its lifetime at the rate it serves, min(r, r_max), is a figure of its own name."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

from mimarsinan.deployment_record.cost.absolute.context import AdmissibilityVerdict
from mimarsinan.deployment_record.cost.write_lifetime import (
    LIFETIME_INFERENCES, LIFETIME_VERDICT, WritePricing)
from mimarsinan.deployment_record.schema.provenance import Band

RATE_VERDICT = "rate_admissible"
LEAST_BATCH = "least_batch_at_required_rate"
LIFETIME_SERVED = "lifetime_hours_at_served_rate"
LIFETIME_SERVED_VERDICT = "lifetime_admissible_at_served_rate"
#: What a declared required rate adds to a pricing, each a term, a verdict or a refusal by name.
RATE_TERMS = (LEAST_BATCH, LIFETIME_SERVED)
RATE_NAMES = (RATE_VERDICT,) + RATE_TERMS
_S_PER_H = 3600.0


def sustained_rate(serves: float, write_period: float, per_inference: float) -> float:
    """r_max = K / (t_rw + K t_c), ``serves`` the K inferences one loading of the weights serves."""
    return serves / (write_period + serves * per_inference)


def least_batch(rate: float, write_period: float, per_inference: float) -> float:
    """K_r = r t_rw / (1 - r t_c), infinite where the inference alone takes 1 / r or longer."""
    slack = 1.0 - rate * per_inference
    return math.inf if slack <= 0.0 else rate * write_period / slack


def served_hours(lifetime_inferences: float, rate: float, sustained: float) -> float:
    """The hours of ``lifetime_inferences`` at the lower of the required and the sustained rate."""
    return lifetime_inferences / (min(rate, sustained) * _S_PER_H)


def _judged(low_fails: bool, high_fails: bool) -> str:
    return "straddles" if low_fails != high_fails else "inadmissible" if low_fails else "admitted"


def _least_batch(ctx: Any, rate: float, policy: Any, e2e: Band, priced: WritePricing) -> Tuple[Optional[Band], str]:
    """(K_r at each corner, or None with why no batch or no closed form states it)."""
    if priced.period_wall is None or priced.exposed is None:
        return None, "the least batch has a closed form for serial writes only"
    k = policy.inferences_per_period
    corners: List[float] = []
    for corner in ("low", "nominal", "high"):
        wall = getattr(priced.period_wall, corner)
        rest = getattr(e2e, corner) - wall / k
        least = least_batch(rate, wall, rest)
        if math.isinf(least):
            return None, (f"at the {corner} times an inference takes {rest:.4g} s without its weight writes, so no "
                          f"batch sustains {rate:g} inferences/s")
        if policy.batch_slots is not None and not policy.load_serves_batch and least > policy.batch_slots:
            return None, (f"at the {corner} times {rate:g} inferences/s needs {least:.4g} inferences per loading of "
                          f"the weights, and a run of the batch pipeline serves {policy.batch_slots}")
        corners.append(least)
    return Band(corners[0], corners[1], corners[2], "r t_rw / (1 - r t_c): the period's write wall t_rw at the "
                                                    "required rate r, t_c the time an inference takes without it"), ""


def price_rate(ctx: Any, e2e: Optional[Band], policy: Any, priced: WritePricing) -> List[AdmissibilityVerdict]:
    """The required rate's verdict, the least batch that meets it and the lifetime at the served rate on a pricing
    context whose write law is priced; nothing where the run requires no rate."""
    rate = policy.min_inference_rate_hz
    if rate is None:
        return []
    if e2e is None:
        reason = f"a required rate is declared but e2e_latency_s is refused: {ctx.refusal_reason('e2e_latency_s')}"
        for name in RATE_NAMES:
            ctx.refuse(name, reason)
        return []
    sustained = Band(1.0 / e2e.high, 1.0 / e2e.nominal, 1.0 / e2e.low, "1 / e2e_latency_s at the declared batch")
    least, why = _least_batch(ctx, rate, policy, e2e, priced)
    if least is None:
        ctx.refuse(LEAST_BATCH, why)
    else:
        ctx.term(LEAST_BATCH, "inferences", least, least.basis)
        why = f"it is met from a batch of {least.low:.4g}-{least.high:.4g} on"
    verdicts = [AdmissibilityVerdict(
        RATE_VERDICT, _judged(sustained.low < rate, sustained.high < rate),
        f"sustains {sustained.low:.4g}-{sustained.high:.4g} inferences/s at K = {policy.batch_k} against "
        f"min_inference_rate_hz {rate:g}; {why}", sustained.basis)]
    return verdicts + _served_lifetime(ctx, rate, sustained, policy, priced)


def _served_lifetime(ctx: Any, rate: float, sustained: Band, policy: Any, priced: WritePricing
                     ) -> List[AdmissibilityVerdict]:
    """The lifetime at min(required, sustained) rate and its verdict against the declared floor; the longest life pairs
    the most endurance with the slowest service, as independent constants allow."""
    floor = policy.min_lifetime_hours
    life = next((t.band for t in priced.terms if t.name == LIFETIME_INFERENCES), None)
    if life is None:
        refused = next((r.reason for r in priced.refusals if r.name == LIFETIME_INFERENCES), None)
        if refused is not None:
            ctx.refuse(LIFETIME_SERVED, refused)
            return []
        return [] if floor is None else [AdmissibilityVerdict(
            LIFETIME_SERVED_VERDICT, "admitted", "no cell is written per inference", "no wear")]
    hours = ctx.term(LIFETIME_SERVED, "h", Band(
        served_hours(life.low, rate, sustained.high), served_hours(life.nominal, rate, sustained.nominal),
        served_hours(life.high, rate, sustained.low), "lifetime_inferences / min(min_inference_rate_hz, 1 / "
        "e2e_latency_s)"), "lifetime_inferences / min(min_inference_rate_hz, 1 / e2e_latency_s)").band
    if floor is None:
        return []
    verdict = _judged(hours.low < floor, hours.high < floor)
    if priced.wear_bounded_below and verdict != "inadmissible":
        ctx.refuse(LIFETIME_SERVED_VERDICT, "the lifetime is an upper bound, which can prove a program inadmissible "
                                            "but never admit one")
        return []
    return [AdmissibilityVerdict(LIFETIME_SERVED_VERDICT, verdict,
                                 f"lifetime {hours.low:.4g}-{hours.high:.4g} h at the served rate against "
                                 f"min_lifetime_hours {floor:g}", f"{LIFETIME_VERDICT}'s endurance at the served rate")]
