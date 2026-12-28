"""A design point that misses its required rate (``min_inference_rate_hz``) is not admitted: the row's verdict is the
worse of the lifetime's and of ``rate_admissible`` at the row's batch, each named, and the document's validation refuses
a row that states the missed rate only beside its admission."""

from __future__ import annotations

import copy
import functools

import pytest

from mimarsinan.deployment_record.cost.absolute.walls.rate import RATE_VERDICT
from mimarsinan.deployment_record.design_point.pricing import executed_record, record_pricing
from mimarsinan.deployment_record.design_point.rows import priced_row
from mimarsinan.deployment_record.design_point.schema import validate_instance
from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks, resolve_platform_physics
from mimarsinan.deployment_record.schema import ComputePartitionRecord
from mimarsinan.mapping.latency.ir import IRLatency
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

from . import programs as P
from .test_rows import _document, _row

RATE = {"min_inference_rate_hz": 100.0}
CHIP = {"target": "neurram", "display_name": "test", "core_types": [], "weight_bits": 8, "claim_class": None,
        "faithfulness": {"class": "approximate", "named": []}, "arithmetic_class": "test", "backing_store": None}


def _judged(verdict, k=1):
    return {"admission": {"verdict": verdict, "at_K": k, "reasons": ["the lifetime"], "refusals": []}}


def _price(verdict, k=1, variant="host", **refusals):
    rated = {} if verdict is None else {"rate_verdict": verdict, "rate_reason": "sustains 40-60 inferences/s"}
    return {"variant": variant, "K": k, "refusals": refusals, **rated}


@pytest.mark.parametrize("lifetime,rate,combined", [
    ("admitted", "admitted", "admitted"), ("admitted", "inadmissible", "inadmissible"),
    ("admitted", "straddles", "straddles"), ("straddles", "inadmissible", "inadmissible"),
    ("straddles", "admitted", "straddles"), ("inadmissible", "admitted", "inadmissible")])
def test_the_verdict_is_the_worse_of_the_two_and_names_both(lifetime, rate, combined):
    admission = priced_row(_judged(lifetime), {"variants": [_price(rate)]}, RATE)["admission"]
    assert admission["verdict"] == combined
    assert admission["verdicts"] == {"lifetime_admissible": lifetime, RATE_VERDICT: rate}
    assert admission["reasons"] == ["the lifetime", f"{RATE_VERDICT}: {rate}, sustains 40-60 inferences/s"]


def test_the_rate_is_the_row_s_own_variant_s_at_its_own_batch():
    prices = [_price("admitted", 1), _price("inadmissible", 16), _price("admitted", 16, "beside")]
    assert priced_row(_judged("admitted", 16), {"variants": prices}, RATE)["admission"]["verdict"] == "inadmissible"
    assert priced_row(_judged("admitted", 1), {"variants": prices}, RATE)["admission"]["verdict"] == "admitted"


@pytest.mark.parametrize("prices,why", [
    ([_price(None, rate_admissible="e2e_latency_s is refused")], "e2e_latency_s is refused"),
    ([_price("admitted", 16)], "K = 1"), ([], "K = 1")])
def test_a_rate_that_no_price_judges_refuses_the_row_by_name(prices, why):
    admission = priced_row(_judged("admitted"), {"variants": prices}, RATE)["admission"]
    assert admission["verdict"] == "refused"
    (refusal,) = admission["refusals"]
    assert refusal["name"] == RATE_VERDICT and refusal["stage"] == "price" and why in refusal["reason"]


def test_a_run_that_requires_no_rate_and_a_refused_row_keep_their_admission():
    pricing = {"variants": [_price(None)]}
    assert priced_row(_judged("straddles"), pricing, {})["admission"] == _judged("straddles")["admission"]
    assert priced_row(_judged("refused"), pricing, RATE)["admission"] == _judged("refused")["admission"]


#: Cores that hold the residual program at once, so it writes nothing per inference and its lifetime is admitted.
CORES = 400


@functools.lru_cache(maxsize=None)
def _resident():
    return _row(CORES)


@functools.lru_cache(maxsize=None)
def _built():
    """The program with its IR's latencies tagged, as Soft Core Mapping tags them: the latency census reads them."""
    program = copy.deepcopy(P.residual_program())
    IRLatency(program.ir).calculate()
    return build_hybrid_mapping_for_pipeline(program.ir, P.platform(CORES))


def _priced(required):
    """The row priced with the edge host on the record plane, under a required rate or none."""
    physics = resolve_platform_physics("neurram", merge_override_blocks({
        "host": host_description_block("jetson_orin_nano_8gb")}))
    platform = {**P.platform(CORES), "platform_physics_resolved": physics.to_dict(),
                **({} if required is None else {"min_inference_rate_hz": required})}
    record = executed_record(_built(), platform, weight_bits=8, label="test", partition=ComputePartitionRecord(
        onchip_params=1, host_params=0, total_params=1, onchip_macs=1, host_macs=0, total_macs=1))
    return priced_row(_resident(), record_pricing({"host": record}, (1, 16)), platform)


def _documented(row):
    return _document([{"row": "test", "role": "figure", "title": "test", "beside_of": None, "label": "test", "chip": CHIP,
                       "budget": {"packed_tiles_F": 10, "fraction": 0.3, "cores": CORES, "rule": "test"}, **row}])


def test_a_built_program_that_misses_its_rate_is_inadmissible_and_the_document_says_so():
    free = _priced(None)
    assert free["admission"] == _resident()["admission"] and free["admission"]["verdict"] == "admitted"
    latency = free["pricing"]["variants"][0]["latency_s"]
    met, missed = _priced(0.5 / latency[2]), _priced(2.0 / latency[0])
    assert met["admission"]["verdict"] == "admitted" and met["admission"]["verdicts"][RATE_VERDICT] == "admitted"
    assert missed["admission"]["verdict"] == "inadmissible"
    assert missed["admission"]["verdicts"] == {"lifetime_admissible": "admitted", RATE_VERDICT: "inadmissible"}
    for row in (free, met, missed):
        assert validate_instance(_documented(row)) == []
    beside = copy.deepcopy(missed)
    beside["admission"] = _resident()["admission"]
    (problem,) = validate_instance(_documented(beside))
    assert "required rate" in problem and "inadmissible" in problem
