"""[thru:w4] The batch pipeline's randomized arm (PL/thru/design.md (d) 'The randomized test's extension'): it draws the
X3a network of its stream applied at P positions (every layer a bank of P instances), a semantics where pipelined
multiplexing is legal, the cores as the arm ``on_scheduled`` draws them, both base forms on, layer_replication on or off,
wavefront_group_cores at all, 3/4 or 1/2 of the drawn cores, B absent, 2, 3 or 5 (the chip stating as many carry
slots) and K inputs from 1, B, B + 1 and 2B + 1; it compares every output bit of every input of the built program with
the identity program run on each input alone, and the same with the inputs in reverse order."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

import mimarsinan.certification.randomized.batch_arm as BA
import mimarsinan.certification.randomized.program as RP
from mimarsinan.certification.randomized.arms import ARMS, ON_PARTITION, ON_SCHEDULED
from mimarsinan.certification.randomized.cost_draws import legal
from mimarsinan.certification.randomized.generator import generate
from mimarsinan.certification.randomized.instance import ANALYTICAL_TTFS, IN_SCOPE_SEMANTICS, STREAMED_LIF
from mimarsinan.certification.randomized.runner import COUNTEREXAMPLE, EQUAL, REFUSED, VACUOUS, instance_for

SEEDS = range(40)


class TestTheDraws:
    def test_the_arm_is_registered_on_its_own_stream(self):
        arm = ARMS[BA.ARM_ID]
        assert arm.stream == BA.ARM_ID and not arm.hypothesis
        assert set(arm.semantics) == {"value", "streamed_lif", "cascaded_ttfs", "synchronized_ttfs", "analytical_ttfs"}
        assert arm.declaration == ARMS[ON_SCHEDULED].declaration

    def test_every_draw_holds_the_base_forms_and_the_four_keys_legally(self):
        seen = Counter()
        for seed in SEEDS:
            _instance, d = BA.draw(seed)
            decl = d.declaration
            assert decl["position_multiplexing"] is True and decl["pipelined_multiplexing"] is True
            assert "residency_plan" not in decl and not legal(decl), legal(decl)
            cores = sum(int(c["count"]) for c in decl["cores"])
            assert all(1 <= int(c["count"]) <= 4 for c in decl["cores"])
            if d.replication:
                assert decl["layer_replication"] is True
                want = max(1, cores * {"all": 4, "3/4": 3, "1/2": 2}[d.limit] // 4)
                assert decl["wavefront_group_cores"] == want
                seen[d.limit] += 1
            else:
                assert "layer_replication" not in decl and "wavefront_group_cores" not in decl
            assert d.slots in (None, 2, 3, 5)
            b = d.slots or 1
            assert d.inputs in (1, b, b + 1, 2 * b + 1)
            assert (decl.get("batch_pipeline_slots"), decl.get("carry_input_slots")) == (d.slots, d.slots)
            assert 2 <= d.positions <= 6
            seen[("slots", d.slots)] += 1
            seen[("replication", d.replication)] += 1
        assert all(seen[("slots", b)] for b in (None, 2, 3, 5)) and seen[("replication", True)] and \
            seen[("replication", False)] and all(seen[limit] for limit in ("all", "3/4", "1/2")), seen

    def test_the_network_is_its_stream_s_x3a_draw(self):
        instance, _d = BA.draw(3)
        assert instance == instance_for(3, ARMS[BA.ARM_ID])

    def test_one_position_is_the_mapper_graph_as_it_was(self):
        instance = generate(11)
        one, plain = RP.mapper_graph(instance, positions=1), RP.mapper_graph(instance)
        ir_one = RP.integer_ir(one, max_axons=None, max_neurons=None, allow_coalescing=False, hardware_bias=True)
        ir_plain = RP.integer_ir(plain, max_axons=None, max_neurons=None, allow_coalescing=False, hardware_bias=True)
        assert [(n.id, tuple(int(s.node_id) for s in n.input_sources.flatten())) for n in ir_one.nodes] == \
            [(n.id, tuple(int(s.node_id) for s in n.input_sources.flatten())) for n in ir_plain.nodes]

    def test_positions_make_every_layer_a_bank_of_p_instances(self):
        instance = generate(11, semantics="value")
        ir = RP.integer_ir(RP.mapper_graph(instance, positions=3), max_axons=None, max_neurons=None,
                           allow_coalescing=False, hardware_bias=True)
        banks = Counter(int(n.weight_bank_id) for n in ir.get_neural_cores() if n.weight_bank_id is not None)
        assert banks and set(banks.values()) == {3}


class TestTheRuns:
    @pytest.fixture(scope="class")
    def verdicts(self):
        return [BA.run_instance(seed) for seed in range(16)]

    def test_no_output_bit_differs_and_refusals_are_named(self, verdicts):
        assert {v.outcome for v in verdicts if v.in_scope} <= {EQUAL, REFUSED, VACUOUS}, [
            (v.seed, v.outcome, v.detail) for v in verdicts if v.outcome not in (EQUAL, REFUSED, VACUOUS)]

    def test_every_verdict_states_whether_the_theorem_covers_its_semantics(self, verdicts):
        assert all(v.in_scope == (v.semantics in IN_SCOPE_SEMANTICS) for v in verdicts)
        assert {v.semantics for v in verdicts if not v.in_scope} == {ANALYTICAL_TTFS}
        assert all(v.to_dict()["in_scope"] == v.in_scope for v in verdicts)

    def test_the_runs_reach_shared_passes_of_several_inputs_and_copies(self, verdicts):
        equal = [v for v in verdicts if v.outcome == EQUAL]
        assert any(v.slots and v.groups and v.shared_passes for v in equal), [v.to_dict() for v in equal]
        assert any(v.copies for v in equal)
        assert all(v.outputs_compared == 2 * v.inputs * v.output_width for v in equal)


class TestThePartitionArm:
    """[partition] The same comparison with the partition stated as data and layers that stay on the chip."""

    @pytest.fixture(scope="class")
    def verdicts(self):
        return [BA.run_instance(seed, arm=ON_PARTITION) for seed in range(60)]

    def test_the_batch_arm_s_own_draws_are_unchanged(self):
        assert BA.draw(7) == BA.draw(7, BA.ARM_ID) and BA.draw(7)[1] != BA.draw(7, ON_PARTITION)[1]
        assert ARMS[ON_PARTITION].stream == ON_PARTITION and not ARMS[ON_PARTITION].hypothesis

    def test_no_output_bit_differs_and_refusals_are_named(self, verdicts):
        assert {v.outcome for v in verdicts} <= {EQUAL, REFUSED, VACUOUS}, [
            (v.seed, v.outcome, v.detail) for v in verdicts if v.outcome not in (EQUAL, REFUSED, VACUOUS)]

    def test_every_verdict_states_its_partition_legally(self, verdicts):
        built = [v for v in verdicts if v.outcome == EQUAL]
        assert built and all({"wavefront_group_ends", "layer_copies"} <= set(v.declaration) for v in built)
        assert all(not legal({k: v.declaration[k] for k in ("wavefront_group_ends", "layer_copies")}) for v in built)

    def test_the_runs_reach_several_groups_copies_and_partly_pinned_programs(self, verdicts):
        equal = [v for v in verdicts if v.outcome == EQUAL]
        assert any(v.groups > 1 and v.copies for v in equal) and any(v.pinned for v in equal)
        assert any(v.slots and v.shared_passes for v in equal)

    def test_a_wrong_output_of_a_partitioned_program_is_a_counterexample(self, monkeypatch):
        """Seeded fault: the first output of every program with a wavefront group is one step off."""
        run = BA.outputs

        def broken(mapping, instance, x):
            out = run(mapping, instance, x)
            if any(getattr(s, "schedule_wavefront", None) is not None for s in mapping.stages):
                out = out.clone()
                out[..., 0] += 1
            return out

        monkeypatch.setattr(BA, "outputs", broken)
        seeds = [v for v in range(60) if BA.run_instance(v, arm=ON_PARTITION).outcome == COUNTEREXAMPLE]
        assert seeds


class TestTheScopeOfAnalyticalTtfs:
    """Analytical TTFS accumulates real values, so the exactness theorem leaves it out by name and the order of a float
    sum may move an output by rounding: such a run is labelled, and a larger difference stays a counterexample."""

    WANT = torch.tensor([[0.25, 0.5], [1.0, 0.0]], dtype=torch.float64)
    STEP = 2.0 ** -23

    def _judged(self, semantics, got, back=None):
        verdict = BA.BatchVerdict(seed=0, semantics=semantics, positions=2, replication=False, limit="all", slots=None,
                                  inputs=2, declaration={}, in_scope=semantics in IN_SCOPE_SEMANTICS)
        return BA.judge(verdict, got, self.WANT if back is None else back, self.WANT), verdict

    def test_equal_outputs_are_equal_under_every_semantics(self):
        assert self._judged(ANALYTICAL_TTFS, self.WANT)[0] == self._judged(STREAMED_LIF, self.WANT)[0] == EQUAL

    def test_a_rounding_difference_is_outside_the_scope_by_name(self):
        outcome, verdict = self._judged(ANALYTICAL_TTFS, self.WANT + 4 * self.STEP)
        assert (outcome, verdict.differ, verdict.differ_reverse) == (BA.OUTSIDE_SCOPE, 4, 0)
        assert verdict.largest_difference == 4 * self.STEP and ANALYTICAL_TTFS in verdict.detail

    def test_the_reversed_inputs_are_judged_alike(self):
        assert self._judged(ANALYTICAL_TTFS, self.WANT, self.WANT + self.STEP)[0] == BA.OUTSIDE_SCOPE

    @pytest.mark.parametrize("difference", [16 * 2.0 ** -23, 0.25, float("nan")])
    def test_a_larger_difference_is_a_counterexample(self, difference):
        assert self._judged(ANALYTICAL_TTFS, self.WANT + difference)[0] == COUNTEREXAMPLE

    def test_a_semantics_in_scope_has_no_rounding(self):
        outcome, verdict = self._judged(STREAMED_LIF, self.WANT + self.STEP)
        assert outcome == COUNTEREXAMPLE and verdict.in_scope

    @pytest.mark.parametrize("seed", [120, 275, 368, 449, 532, 1003])
    def test_the_seeds_that_differed_by_rounding_are_no_counterexamples(self, seed):
        verdict = BA.run_instance(seed)
        assert verdict.semantics == ANALYTICAL_TTFS and not verdict.in_scope
        assert verdict.outcome in (EQUAL, BA.OUTSIDE_SCOPE), (verdict.outcome, verdict.largest_difference)
