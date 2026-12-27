"""The batch pipeline's two counts that are not per run: the output stage's lane work is stated per input, and a batch
of K inferences loads the program's weights once in each of its ceil(K / B) runs. Both on both planes."""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from math import ceil

import pytest

from mimarsinan.deployment_record.cost.absolute import price_absolute
from mimarsinan.deployment_record.cost.absolute.report import record_write_inputs
from mimarsinan.deployment_record.cost.absolute.step_choice import price_step
from mimarsinan.deployment_record.cost.absolute.walls.static_power import NO_STATIC
from mimarsinan.deployment_record.cost.absolute.writes import WriteInputs, price_write_inputs
from mimarsinan.deployment_record.cost.host_terms import write_link_bytes
from mimarsinan.deployment_record.design_point.endurance import k_star, lifetime_at
from mimarsinan.deployment_record.design_point.timeline import ProgramWrites
from mimarsinan.deployment_record.objectives.context import candidate_context_from_platform
from mimarsinan.deployment_record.platform_physics import get_platform_physics
from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
from mimarsinan.deployment_record.platform_physics.hosts.store import store_byte_energy
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks, resolve_platform_physics
from mimarsinan.deployment_record.quantities import batch_rounds as BR
from mimarsinan.deployment_record.quantities.from_record import from_record
from mimarsinan.deployment_record.quantities.write_law import record_write_census

from unit.mapping.lanes.test_lane_shape_walk import FIXTURES

from .test_batch_pipeline_pricer import NO_HOST, _facts, _platform
from .test_planes import _both_planes, _pipelined

LANES = {"onchip_arithmetic": {"classes": ["L"], "lanes_per_core": 1, "lane_block": "ng45_os_lane"}}
WORK = {"clamp": 700, "add": 41}


def _candidate(b, k, **extra):
    facts = _facts(b, segments=2)
    return candidate_context_from_platform(
        _platform(b, k, core_semantics="mvm", activation_bits=4, readout_law={"adc_bits": 8, "range": "calibrated",
                                                                               "mult_bits": 16}, **LANES, **extra),
        latency_steps=facts.latency_steps, programming=facts.programming, carry=facts.carry, passes=facts.passes,
        lane_ops=WORK, **NO_HOST)


def _quantities(context):
    from mimarsinan.deployment_record.quantities.from_candidate import from_candidate

    return from_candidate(layout=None, chip_param_capacity=None, total_params=None, host_side_segment_count=None,
                          context=context)


@pytest.fixture(scope="module")
def records():
    """The residual block on 3 cores (two groups or more, so weights are rewritten) at B absent and 2, sealed."""
    out = {}
    for b in (None, 2):
        platform, program = _pipelined("residual", "groups")
        if b is not None:
            platform.update(batch_pipeline_slots=b, carry_input_slots=b, inference_batch_K=b)
        out[b] = _both_planes(platform, program, FIXTURES["residual"][2])[2]
    return out


def _at(record, **declared):
    return dataclasses.replace(record, identity=dataclasses.replace(
        record.identity, platform={**record.identity.platform, **declared}))


def _with_lanes(record):
    return dataclasses.replace(record, output_stage={"label": "executed", "classes": ["L"], "lanes_per_core": 1,
                                                     "deployed": {"lane_ops": dict(WORK)}})


class TestTheLaneWorkIsPerInput:
    @pytest.mark.parametrize("b,k", [(None, 16), (2, 16), (4, 16)])
    def test_the_candidate_plane_states_one_input_s_lane_work_at_every_b(self, b, k):
        assert _quantities(_candidate(b, k)).get("lane_ops").value == sum(WORK.values())

    @pytest.mark.parametrize("b,k", [(None, 16), (2, 16)])
    def test_the_record_plane_states_one_input_s_lane_work_at_every_b(self, records, b, k):
        record = _at(_with_lanes(records[b]), inference_batch_K=k)
        assert from_record(record).get("lane_ops").value == sum(WORK.values())

    @pytest.mark.parametrize("k", [1, 3, 5])
    def test_a_partial_round_runs_its_empty_slots_too(self, records, k):
        """At B 2 a batch of 5 runs three rounds of two slots: 6 slots of lane work over 5 inferences."""
        expected = float(sum(WORK.values()) * Fraction(2 * ceil(k / 2), k))
        record = _at(_with_lanes(records[2]), inference_batch_K=k)
        assert from_record(record).get("lane_ops").value == pytest.approx(expected)
        assert _quantities(_candidate(2, k)).get("lane_ops").value == pytest.approx(expected)

    def test_b_without_a_batch_withholds_it_by_name(self):
        q = _quantities(_candidate(2, None))
        assert not q.has("lane_ops") and "inference_batch_K" in q.withheld_reason("lane_ops")

    def test_the_lane_time_per_inference_is_equal_at_every_b(self):
        physics = resolve_platform_physics("generic_estimated_22nm", None, "ng45_os_lane")

        def lanes(b):
            q = _quantities(_candidate(b, 16, cores_per_tile_resolved=1, tile_grid_rows_resolved=1,
                                       tile_grid_cols_resolved=4))
            full = {t.name: t.value for t in price_absolute(q, physics).terms}["e2e_latency_s"]
            bare = physics.constants.copy()
            bare["t_lane_op"] = dataclasses.replace(bare["t_lane_op"], low=0.0, nominal=0.0, high=0.0)
            without = {t.name: t.value for t in price_absolute(
                q, dataclasses.replace(physics, constants=bare)).terms}["e2e_latency_s"]
            return full - without

        assert lanes(4) == pytest.approx(lanes(None), rel=1e-6) and lanes(None) > 0.0


class TestEachRunLoadsTheWeights:
    @pytest.mark.parametrize("k", [2, 4, 5, 6])
    def test_the_write_law_equals_the_per_run_count_on_the_record_plane(self, records, k):
        """The bytes a run rewrites, per inference, by the two counts that state them: the per-run count of the
        reprogrammed bytes and the write law's payload."""
        record = _at(records[2], inference_batch_K=k)
        writes = record_write_census(record)
        payload = sum(p.payload_bytes for p in writes.census.census.passes)
        assert payload > 0
        per_run = from_record(record).get("reprogrammed_bytes").value
        assert payload / writes.policy.inferences_per_period == pytest.approx(per_run)
        assert writes.policy.inferences_per_period == pytest.approx(k / ceil(k / 2))

    @pytest.mark.parametrize("k", [2, 4, 6])
    def test_the_exposed_write_time_does_not_fall_beyond_one_run(self, records, k):
        physics = get_platform_physics("generic_estimated_22nm")

        def exposed(batch):
            return price_write_inputs(record_write_inputs(_at(records[2], inference_batch_K=batch)), physics)

        assert exposed(k).exposed.nominal == pytest.approx(exposed(2).exposed.nominal)
        assert exposed(k).energy.nominal == pytest.approx(exposed(2).energy.nominal)
        assert exposed(1).exposed.nominal == pytest.approx(2 * exposed(2).exposed.nominal)

    @pytest.mark.parametrize("k", [2, 5, 6])
    def test_the_store_s_bytes_over_the_link_are_a_run_s_over_its_inferences(self, records, k):
        """The payload that streams from a host-owned store, in the estimate and in a step's own price."""
        host = host_description_block("jetson_orin_nano_8gb")
        physics = resolve_platform_physics("generic_estimated_22nm", merge_override_blocks({"host": host}))
        inputs = record_write_inputs(_at(records[2], inference_batch_K=k))
        payload = sum(p.payload_bytes for p in inputs.census.passes) * ceil(k / 2) / k
        assert payload > 0 and write_link_bytes(inputs).store == pytest.approx(payload)
        step = price_step(inputs.census, physics, inputs.policy, static=NO_STATIC)
        link = step.write.nominal - price_write_inputs(inputs, physics).energy.nominal
        assert link == pytest.approx(payload * store_byte_energy(physics).nominal * 1e3)

    @pytest.mark.parametrize("k", [1, 2, 4])
    def test_both_planes_price_the_same_writes(self, k):
        platform, program = _pipelined("residual", "groups")
        platform.update(batch_pipeline_slots=2, carry_input_slots=2, inference_batch_K=k)
        candidate, sealed, _record = _both_planes(platform, program, FIXTURES["residual"][2])
        for key in ("runtime_written_cells", "period_rewrite_bytes", "max_writes_per_cell_per_inference"):
            assert candidate.get(key).value == pytest.approx(sealed.get(key).value), key

    @pytest.mark.parametrize("k", [1, 7, 64])
    def test_without_slots_the_batch_itself_serves(self, records, k):
        policy = record_write_census(_at(records[None], inference_batch_K=k)).policy
        assert policy.inferences_per_period == k and isinstance(policy.inferences_per_period, int)

    def test_overlapped_writes_hide_behind_the_compute_of_the_run(self):
        """Two inferences share a pass's compute at B 2, so per inference a write hides behind half of it."""
        physics = get_platform_physics("generic_estimated_22nm")
        inputs = WriteInputs.of(_candidate(2, 2, write_overlap={"mode": "overlapped"}).writes)
        priced = price_write_inputs(inputs, physics)
        assert priced.exposed is not None, priced.refusals
        cycle, port = physics.band("t_cycle").nominal, physics.band("t_program_per_byte").nominal
        passes = inputs.census.passes
        walls = [port * p.payload_bytes for p in passes]
        assert any(walls) and all(p.compute_steps for p in passes)
        n = len(passes)
        assert priced.exposed.nominal == pytest.approx(sum(
            max(0.0, walls[(i + 1) % n] - cycle * passes[i].compute_steps) / 2 for i in range(n)))


def test_the_smallest_admitting_batch_stops_at_the_inputs_a_run_serves(records):
    """A floor that needs a batch of more than B: no batch admits, by name, since every run loads again."""
    record = _at(records[2], inference_batch_K=2, inference_rate_hz=30.0, min_lifetime_hours=43_800.0)
    writes = record_write_census(record)
    program = ProgramWrites(writes.policy, writes.census)
    physics = get_platform_physics("neurram")
    reading = k_star(program, physics, record.identity.platform, (1, 2, 64))
    assert reading["per_corner"]["low"] is None and "no batch up to 2 admits" in reading["no_K_admits"]
    at = {k: lifetime_at(program, physics, record.identity.platform, k)["hours"] for k in (2, 64)}
    assert at[2] == pytest.approx(at[64])


def test_the_two_readings_of_a_batch():
    assert [BR.runs_per_batch(k, 4) for k in (1, 4, 5, 16)] == [1, 1, 2, 4]
    assert [BR.inferences_per_period(k, 4) for k in (1, 4, 5, 16)] == [1, 4, 2.5, 4.0]
    assert BR.period_inferences({"inference_batch_K": 9}) == 9 and BR.period_inferences({}) is None
