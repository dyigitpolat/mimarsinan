"""The required inference rate (``min_inference_rate_hz``): the rate a program sustains at its batch, weight writes and
host work included, judged beside the endurance verdict, with the least batch that meets it and the lifetime at the
rate the chip serves. Undeclared, no term, refusal or verdict is added, and the endurance fields stay as they were."""

from __future__ import annotations

import dataclasses
import math

import pytest

from mimarsinan.deployment_record.cost.absolute import price_absolute
from mimarsinan.deployment_record.cost.absolute.walls import rate as RT
from mimarsinan.deployment_record.cost.absolute.writes import WriteInputs
from mimarsinan.deployment_record.introspection.scaling_ladder_reading import write_law_columns
from mimarsinan.deployment_record.platform_physics import get_platform_physics
from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks, resolve_platform_physics
from mimarsinan.deployment_record.quantities.write_law import WriteLawError, WritePolicy, write_policy_of

from unit.deployment_record.test_store_routing_uj3 import BASE, CARRY, SEGMENT, _census, _q

HOST = resolve_platform_physics("generic_estimated_22nm", merge_override_blocks({
    "host": host_description_block("jetson_orin_nano_8gb")}))
NEURRAM = get_platform_physics("neurram")
LIFE = dict(inference_rate_hz=30.0, min_lifetime_hours=43_800.0)
#: A program with host work: two operators of 1e6 multiply-accumulates and their crossings.
VALUES = dict(BASE, **CARRY, **SEGMENT, **{"host_macs": 1e6, "compute_op_count": 2})
WEAR = {"written_extents": [[(10, 10)], []], "most_written": 1}


def _writes(k, required=None, physics=HOST, payload=4_000_000, **policy):
    declared = {"write_granularity": "cell", **policy}
    return WriteInputs(census=_census(payload=payload, cells=payload // 4),
                       policy=WritePolicy(batch_k=k, min_inference_rate_hz=required, **declared), **WEAR)


def _priced(k, required=None, physics=HOST, values=VALUES, **policy):
    return price_absolute(_q(**values), physics, writes=_writes(k, required, physics, **policy))


def _terms(pricing):
    return {t.name: t.band for t in pricing.terms}


def _verdicts(pricing):
    return {v.name: v for v in pricing.verdicts}


def _refused(pricing):
    return {r.name: r.reason for r in pricing.refusals}


class TestTheClosedForm:
    @pytest.mark.parametrize("wall,rest,rate", [(1.0744, 3.88e-3, 30.0), (0.33, 0.001, 30.0), (2.0, 0.02, 10.0)])
    def test_the_least_batch_is_the_first_that_sustains_the_rate(self, wall, rest, rate):
        least = RT.least_batch(rate, wall, rest)
        first = next(k for k in range(1, 10_000) if RT.sustained_rate(k, wall, rest) >= rate)
        assert math.ceil(least) == first
        assert RT.sustained_rate(least, wall, rest) == pytest.approx(rate, rel=1e-12)

    def test_no_batch_where_the_inference_alone_takes_the_period(self):
        assert RT.least_batch(30.0, 1.0, 1 / 30) == math.inf and RT.least_batch(30.0, 0.0, 0.05) == math.inf
        assert RT.least_batch(30.0, 0.0, 0.01) == 0.0

    def test_hermes_with_the_jetson_host_needs_more_batch_for_the_rate_than_for_endurance(self):
        """The plan check's point (ImageNet ResNet-18 on 64 cores): 1.0744 s of writes, 3.88 ms on the chip alone and
        22.30 ms with the host give 36.5 and 97.4 beside an endurance batch of 63.7."""
        assert RT.least_batch(30.0, 1.0744, 3.88e-3) == pytest.approx(36.5, abs=0.05)
        assert RT.least_batch(30.0, 1.0744, 22.30e-3) == pytest.approx(97.4, abs=0.1)


class TestTheVerdict:
    def test_it_judges_the_priced_latency_with_its_writes_and_its_host(self):
        latency = _terms(_priced(16))["e2e_latency_s"]
        for required, verdict in ((0.5 / latency.high, "admitted"), (2.0 / latency.low, "inadmissible"),
                                  (1.0 / latency.nominal, "straddles")):
            pricing = _priced(16, required)
            judged = _verdicts(pricing)[RT.RATE_VERDICT]
            assert judged.verdict == verdict, required
            assert "min_inference_rate_hz" in judged.reason and "K = 16" in judged.reason
            assert "energy_per_inference_mj" in _terms(pricing)  # a verdict suppresses no price

    def test_without_the_host_or_the_writes_the_same_rate_would_pass(self):
        """The rate a chip-only or a write-free reading admits, and the full one does not."""
        alone = dict(VALUES, host_macs=0, compute_op_count=0, segment_in_bytes=0, segment_out_bytes=0,
                     host_link_transfers=0)
        full, chip = (_terms(_priced(16, values=v))["e2e_latency_s"] for v in (VALUES, alone))
        required = 0.5 * (1 / full.low + 1 / chip.low)
        assert _verdicts(_priced(16, required))[RT.RATE_VERDICT].verdict == "inadmissible"
        assert _verdicts(_priced(16, required, values=alone))[RT.RATE_VERDICT].verdict != "inadmissible"

    def test_the_least_batch_is_the_priced_boundary(self):
        required = 4.0
        least = _terms(_priced(1, required))[RT.LEAST_BATCH]
        for corner in ("nominal", "high"):
            k = math.ceil(getattr(least, corner))
            at, below = (getattr(_terms(_priced(b, required))["e2e_latency_s"], corner) for b in (k, k - 1))
            assert k > 1 and 1 / at >= required > 1 / below, corner
        assert _terms(_priced(64, required))[RT.LEAST_BATCH].nominal == pytest.approx(least.nominal, rel=1e-9)

    def test_no_batch_is_refused_by_name(self):
        pricing = _priced(16, 1e6)
        assert RT.LEAST_BATCH not in _terms(pricing) and "no batch sustains" in _refused(pricing)[RT.LEAST_BATCH]
        assert _verdicts(pricing)[RT.RATE_VERDICT].verdict == "inadmissible"

    def test_a_batch_pipeline_never_serves_more_than_its_slots(self):
        required = 4.0
        least = _terms(_priced(1, required))[RT.LEAST_BATCH].high
        slots = math.ceil(least) - 1
        assert "a run of the batch pipeline serves" in _refused(_priced(slots, required, batch_slots=slots))[
            RT.LEAST_BATCH]
        assert RT.LEAST_BATCH in _terms(_priced(slots, required, batch_slots=slots + 1))

    def test_a_refused_latency_refuses_every_reading_by_name(self):
        values = {k: v for k, v in VALUES.items() if k != "latency_steps"}
        pricing = _priced(16, 4.0, values=values)
        for name in RT.RATE_NAMES:
            assert "e2e_latency_s is refused" in _refused(pricing)[name], name
        assert RT.RATE_VERDICT not in _verdicts(pricing)

    def test_a_gated_profile_refuses_it_too(self):
        pricing = _priced(16, 4.0, physics=get_platform_physics("sram_cim_macro"))
        assert set(RT.RATE_NAMES) <= set(_refused(pricing))


class TestTheLifetimeAtTheServedRate:
    def _at(self, required, floor=LIFE["min_lifetime_hours"]):
        return _priced(16, required, physics=NEURRAM, values=dict(BASE, **CARRY), inference_rate_hz=30.0,
                       min_lifetime_hours=floor)

    def test_a_missed_rate_serves_the_sustained_one(self):
        pricing = self._at(1e3)
        terms = _terms(pricing)
        life, latency = terms["lifetime_inferences"], terms["e2e_latency_s"]
        served = terms[RT.LIFETIME_SERVED]
        assert served.nominal == pytest.approx(life.nominal * latency.nominal / 3600.0, rel=1e-12)
        assert served.low == pytest.approx(life.low * latency.low / 3600.0, rel=1e-12)
        assert served.high == pytest.approx(life.high * latency.high / 3600.0, rel=1e-12)
        assert served.nominal > terms["lifetime_hours"].nominal * 30.0 / 1e3

    def test_a_met_rate_serves_the_required_one(self):
        slow = 0.1 / _terms(self._at(None))["e2e_latency_s"].high
        terms = _terms(self._at(slow))
        for corner in ("low", "nominal", "high"):
            assert getattr(terms[RT.LIFETIME_SERVED], corner) == pytest.approx(
                getattr(terms["lifetime_inferences"], corner) / (slow * 3600.0), rel=1e-12)

    def test_the_floor_is_judged_on_it_beside_the_endurance_verdict(self):
        pricing = self._at(1e3)
        verdicts, hours = _verdicts(pricing), _terms(pricing)[RT.LIFETIME_SERVED]
        for floor, verdict in ((hours.low / 2, "admitted"), (hours.high * 2, "inadmissible")):
            again = _verdicts(self._at(1e3, floor=floor))
            assert again[RT.LIFETIME_SERVED_VERDICT].verdict == verdict
        assert {"lifetime_admissible", RT.LIFETIME_SERVED_VERDICT, RT.RATE_VERDICT} == set(verdicts)

    def test_an_upper_bound_never_admits(self):
        """A census that places no core bounds the wear from below only."""
        writes = dataclasses.replace(_writes(16, 1e-9, NEURRAM, min_lifetime_hours=1e-9, physical_cores=1),
                                     most_written=None)
        pricing = price_absolute(_q(**BASE, **CARRY), NEURRAM, writes=writes)
        assert RT.LIFETIME_SERVED in _terms(pricing)
        assert "never admit" in _refused(pricing)[RT.LIFETIME_SERVED_VERDICT]

    def test_a_program_that_writes_nothing_is_admitted(self):
        pricing = price_absolute(_q(**BASE, **CARRY), NEURRAM, writes=dataclasses.replace(
            _writes(16, 1.0, NEURRAM, payload=0, **LIFE), most_written=0))
        assert _verdicts(pricing)[RT.LIFETIME_SERVED_VERDICT].verdict == "admitted"
        assert _terms(pricing)[RT.LEAST_BATCH].high == 0.0


class TestTheDeclaration:
    def test_undeclared_nothing_is_added(self):
        plain = _priced(16, **LIFE)
        rated = _priced(16, 4.0, **LIFE)
        assert not set(RT.RATE_NAMES) & (set(_terms(plain)) | set(_refused(plain)) | set(_verdicts(plain)))
        added = set(RT.RATE_NAMES) | {RT.LIFETIME_SERVED_VERDICT}
        assert [t for t in rated.terms if t.name not in added] == list(plain.terms)
        assert [r for r in rated.refusals if r.name not in added] == list(plain.refusals)
        assert [v for v in rated.verdicts if v.name not in added] == list(plain.verdicts)

    def test_it_needs_a_batch(self):
        with pytest.raises(WriteLawError, match="inference_batch_K"):
            write_policy_of({"min_inference_rate_hz": 30.0})
        policy = write_policy_of({"min_inference_rate_hz": 30, "inference_batch_K": 4})
        assert policy is not None and policy.min_inference_rate_hz == 30.0

    def test_the_ladder_s_columns_carry_it_only_where_declared(self):
        plain, rated = (write_law_columns(p, 16) for p in (_priced(16, **LIFE), _priced(16, 4.0, **LIFE)))
        assert not set(RT.RATE_NAMES) & set(plain["terms"])
        assert rated["terms"][RT.LEAST_BATCH] is not None
        assert {v["name"] for v in rated["verdicts"]} - {v["name"] for v in plain["verdicts"]} == {
            RT.RATE_VERDICT, RT.LIFETIME_SERVED_VERDICT}
