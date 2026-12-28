"""One size rule for the values a program keeps between its passes, on a chip that declares no backing store.

A value-domain program keeps its live values at the value grid (``activation_bits``), as its carry and the on-chip
buffer of its wavefront groups are sized; a spiking program keeps what the pass transfer buffers. The candidate
estimate and the sealed record give one verdict, and the refusal states the size it compared. The metric
``carry_peak_live_bytes`` stays the transfer's size on every program."""

from __future__ import annotations

import pytest

from mimarsinan.deployment_record.cost.absolute.context import PricingContext
from mimarsinan.deployment_record.design_point.pricing import executed_record
from mimarsinan.deployment_record.objectives.context import candidate_context_from_platform
from mimarsinan.deployment_record.platform_physics.hosts import store as ST
from mimarsinan.deployment_record.quantities.from_candidate import from_candidate
from mimarsinan.deployment_record.quantities.from_record import from_record
from mimarsinan.deployment_record.quantities.planes import live_carry as LC
from mimarsinan.deployment_record.quantities.value_domain import ValueDomainCensusError, value_bytes
from mimarsinan.mapping.support.schedule.pass_carry import carry_census_from_spans
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE, VERBATIM
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

from unit.deployment_record import test_store_devices as SDT
from unit.mapping.lanes.lane_planes import STEPS, TRANSFER
from unit.mapping.pipelined_multiplexing.test_planes import _ladder_noc, _pipelined

METRIC, AT_GRID = "carry_peak_live_bytes", "carry_peak_live_value_bytes"
BITS, BUFFER = 4, SDT.BUFFER
#: 130 values live over the first pass boundary, 90 over the second.
SPANS, PEAK_VALUES = ((1, 100, 0, 1), (2, 60, 1, 2), (3, 30, 0, 2)), 130


@pytest.fixture(scope="module", params=["one input", "two inputs"])
def program(request):
    """The residual pipelined program on 3 cores, whose groups hand values on (for one input, or for two under the
    batch pipeline): its platform, its planned candidate and its built mapping."""
    platform, lanes = _pipelined("residual", "groups")
    if request.param == "two inputs":
        platform.update(batch_pipeline_slots=2, carry_input_slots=2, inference_batch_K=5)
    scheduled, _specs = _ladder_noc(lanes, platform, 10)
    return platform, scheduled.facts, build_hybrid_mapping_for_pipeline(lanes.ir, platform)


def _views(program, **declared):
    """The program's quantities on the candidate plane and in the sealed record, on the platform with ``declared``."""
    platform, facts, mapping = program
    platform = {**platform, **declared}
    context = candidate_context_from_platform(platform, latency_steps=facts.latency_steps, carry=facts.carry,
                                              programming=facts.programming, passes=facts.passes)
    candidate = from_candidate(layout=None, chip_param_capacity=None, total_params=None, host_side_segment_count=None,
                               context=context)
    record = executed_record(mapping, platform, weight_bits=4, label="no store", timesteps=STEPS,
                             pass_transfer=TRANSFER)
    return candidate, from_record(record)


def _verdicts(program, **declared):
    """Why each plane refuses the program on a chip without a store (None: accepted), candidate first."""
    physics = SDT._physics(store=ST.NONE)
    return [ST.store_refusal(PricingContext.create(view, physics)) for view in _views(program, **declared)]


def _live(program):
    """The program's peak live values: at one window step the transfer buffers one byte each."""
    return int(program[1].carry["peak_live_bytes"])


class TestAValueDomainProgram:
    def test_it_is_accepted_where_its_values_fit_at_the_grid(self, program):
        need = value_bytes(_live(program), BITS)
        assert need < _live(program)
        assert _verdicts(program, core_semantics="mvm", activation_bits=BITS, carry_buffer_bytes=need) == [None, None]

    def test_it_is_refused_with_its_size_where_they_do_not(self, program):
        need = value_bytes(_live(program), BITS)
        candidate, record = _verdicts(program, core_semantics="mvm", activation_bits=BITS, carry_buffer_bytes=need - 1)
        assert candidate == record and candidate is not None
        assert f"{need} B at most, at the value grid" in candidate and f"buffer of {need - 1} B" in candidate

    def test_without_the_grid_it_is_refused_by_name(self, program):
        candidate, record = _verdicts(program, core_semantics="mvm", carry_buffer_bytes=1 << 20)
        assert candidate == record and "activation_bits" in candidate

    def test_the_metric_keeps_the_transfer_s_size_on_both_planes(self, program):
        for view in _views(program, core_semantics="mvm", activation_bits=BITS, carry_buffer_bytes=1 << 20):
            assert view.get(METRIC).value == _live(program)
            assert view.get(AT_GRID).value == value_bytes(_live(program), BITS)

    def test_a_chip_without_a_buffer_keeps_nothing(self, program):
        for refusal in _verdicts(program, core_semantics="mvm", activation_bits=BITS):
            assert "do not fit" in refusal and "buffer of 0 B" in refusal


class TestASpikingProgram:
    def test_it_keeps_the_size_of_the_pass_transfer(self, program):
        need = _live(program)
        assert _verdicts(program, carry_buffer_bytes=need) == [None, None]
        candidate, record = _verdicts(program, carry_buffer_bytes=need - 1)
        assert candidate == record and f"{need} B at most, at the size the passes transfer" in candidate

    def test_its_views_state_no_size_at_a_value_grid(self, program):
        for view in _views(program, carry_buffer_bytes=1 << 20):
            assert AT_GRID not in set(view.keys()) | set(view.withheld)


class TestThePrice:
    """The verdict decides whether the program is priced, never at what price."""

    VALUES = dict(SDT.TestNoStore.VALUES, **{METRIC: 2 * BUFFER})

    def _price(self, **change):
        physics = SDT._physics(store=ST.NONE, extra=SDT.TestNoStore.EXTRA)
        return SDT._priced(physics, writes=SDT._writes(payload=0), **{**self.VALUES, **change})

    def test_values_that_fit_at_the_grid_are_priced_as_on_a_wide_buffer(self):
        terms, refused = self._price(**{AT_GRID: BUFFER})
        plain, _ = self._price(**{METRIC: 640})
        assert "energy_per_inference_mj" in terms, refused
        assert {n: t.value for n, t in terms.items()} == {n: t.value for n, t in plain.items()}

    def test_the_refusal_states_the_compared_size_in_whole_bytes(self):
        _terms, refused = self._price(**{AT_GRID: 1234567})
        assert "(1234567 B at most, at the value grid)" in refused["e2e_latency_s"]
        assert f"buffer of {BUFFER} B" in refused["e2e_latency_s"]


class TestTheSizeRule:
    @staticmethod
    def _census(transfer, steps):
        return carry_census_from_spans(SPANS, boundary_count=3, timesteps=steps, transfer=transfer)

    @pytest.mark.parametrize("transfer", [COLLAPSE, VERBATIM])
    @pytest.mark.parametrize("steps", [1, 8, 32, 300])
    def test_the_domain_decides_the_size_whatever_the_transfer(self, transfer, steps):
        census = self._census(transfer, steps)
        for bits in (4, 8, 16):
            platform = {"core_semantics": "mvm", "activation_bits": bits}
            assert LC.peak_live_bytes(census, steps, platform)[0] == value_bytes(PEAK_VALUES, bits)
        assert LC.peak_live_bytes(census, steps, {})[0] == census["peak_live_bytes"]

    def test_a_program_that_keeps_nothing_needs_no_grid(self):
        census = carry_census_from_spans((), boundary_count=3, timesteps=1, transfer=COLLAPSE)
        assert LC.peak_live_bytes(census, 1, {"core_semantics": "mvm"})[0] == 0

    def test_values_without_a_grid_or_a_window_have_no_size_and_a_reason(self):
        census = self._census(COLLAPSE, 1)
        need, why = LC.peak_live_bytes(census, 1, {"core_semantics": "mvm"})
        assert need is None and "activation_bits undeclared" in why
        need, why = LC.peak_live_bytes(census, None, {"core_semantics": "mvm", "activation_bits": 4})
        assert need is None and "window" in why

    def test_a_census_of_no_whole_number_of_values_refuses_by_name(self):
        census = dict(self._census(COLLAPSE, 32), peak_live_bytes=131, carried_bytes=380)
        with pytest.raises(ValueDomainCensusError, match="131"):
            LC.peak_live_bytes(census, 32, {"core_semantics": "mvm", "activation_bits": 4})
