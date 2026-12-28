"""The run on source names (condition ``source-names``): on clean programs every read of the deployment and of the
single-pass plan is the program's, and every fault written into an executor's code is named, among them the two that a
comparison of the two runs with each other and a sampled run both miss (a stage input read in reverse order, a bias
dropped in the per-cycle branch)."""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import pickle

import numpy as np
import pytest
import torch

import mimarsinan.chip_simulation.value_run.value_execution as value_execution
import mimarsinan.mapping.ir.gather_plan as gather_plan
import mimarsinan.spiking.segment_boundary as segment_boundary
from mimarsinan.certification.program_check.report import ASSUMED_CONDITION, ESTABLISHED
from mimarsinan.certification.program_check.source_run.names import IMAGES, SourceNameRefusal, SourceNames
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.certification.randomized.instance import (
    CASCADED_TTFS, STREAMED_LIF, SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, VALUE, WINDOWED_LIF,
)

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S
from unit.certification.program_check import unit_vehicles as U

ENTRY = "buf[:, : s.size].to(dtype)"


def _rules(result) -> set:
    """The rules of every finding, a run that stopped (undecided) included."""
    return set(result.found)


# -- the names ---------------------------------------------------------------------------------------------------------
class TestNames:
    def test_a_name_states_its_neuron_and_its_row(self):
        names = SourceNames({-2: 5, 0: 7, 3: 4}, slots=3, window=4, bits=7)
        assert names.planes > 1 and names.rows == 3 * IMAGES * names.planes and names.magnitude <= 7
        numbers = np.concatenate([names.numbers(np.int64(n), np.arange(w)) for n, w in ((-2, 5), (0, 7), (3, 4))])
        assert len(np.unique(numbers)) == 16 and numbers.min() > 0
        values = names.values(numbers, np.arange(names.rows))
        assert len(torch.unique(values.T, dim=0)) == 16                 # every neuron's column of digits is its own
        assert all(not set(a.tolist()) & set(b.tolist()) for i, a in enumerate(values) for b in values[:i])
        assert names.read(values[:, 9], np.arange(names.rows)) == "node 0[4]"

    def test_a_train_averages_to_its_name_and_names_each_step(self):
        for window in (1, 2, 15, 64):
            names = SourceNames({-2: 9}, slots=1, window=window, bits=20)
            values = names.raw_input(9)
            train = names.train(values)
            assert torch.equal(train.sum(dim=0) / window, values)
            assert len({float(v) for v in train[:, 0, 3]}) == window
            assert float((train - values).abs().max()) < 0.5

    def test_names_that_do_not_fit_the_format_are_refused(self):
        with pytest.raises(SourceNameRefusal, match="names beyond"):
            SourceNames({-2: 1 << 30}, slots=64, window=1, bits=9)


# -- clean programs ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("semantics", S.COVERED)
def test_every_read_of_a_clean_program_is_the_programs(semantics):
    for deployment in S.deployments(semantics):
        results = S.executor_results(deployment)
        for name, result in results.items():
            assert result.status == ESTABLISHED and not result.violation_count, (name, [
                v.text() for v in result.violations])
            assert result.checked > 0
        assert "0 differ" in results["source-names"].note


def test_the_random_programs_hold_pins_and_delays():
    from mimarsinan.mapping.latency.chip import PINNED_LATENCIES
    from mimarsinan.mapping.packing.pass_timing import replay_delays

    stages = [s for d in S.deployments(STREAMED_LIF) for s in P.neural(d.program)]
    assert any(getattr(s.hard_core_mapping, PINNED_LATENCIES, None) is not None for s in stages)
    assert any(any(replay_delays(s).values()) for s in stages)


@pytest.mark.parametrize("semantics", [CASCADED_TTFS, SYNCHRONIZED_TTFS])
def test_an_executor_without_stand_ins_stays_assumed_by_name(semantics):
    results = S.executor_results(S.deployments(semantics, 1)[0], S.DeployedExecutor(lambda program: None))
    for name in S.CONDITIONS:
        assert results[name].status == ASSUMED_CONDITION and semantics in results[name].note


@pytest.mark.parametrize("semantics", S.COVERED)
def test_the_run_leaves_the_program_byte_identical(semantics):
    deployment = S.deployments(semantics)[0]
    before = _digests(deployment)
    S.executor_results(deployment)
    assert _digests(deployment) == before


def _digests(deployment) -> list:
    return [hashlib.sha256(pickle.dumps(p)).hexdigest() for p in (deployment.program, deployment.identity)]


# -- faults in the executors' code -------------------------------------------------------------------------------------
#: Per fault: the semantics whose executor holds it, the fault, the rules that name it.
FAULTS = {
    "stage input in reverse order": ((STREAMED_LIF, SYNCHRONIZED_LIF, WINDOWED_LIF, VALUE), functools.partial(
        S.assembled, ENTRY, "buf[:, : s.size].flip(1).to(dtype)"), {"stage_entry", "delivered_name"}),
    "one image read for the whole batch": ((STREAMED_LIF, SYNCHRONIZED_LIF, VALUE), functools.partial(
        S.assembled, ENTRY, "buf[:1, : s.size].to(dtype)"), {"stage_entry", "delivered_name"}),
    "stage input in global time": ((STREAMED_LIF,), functools.partial(
        S.packed, "local = cycle - bucket.latency", "local = cycle"), {"delivered_name"}),
    "carried train in global time": ((STREAMED_LIF,), functools.partial(
        S.carried, "local = cycle - latency", "local = cycle"), {"delivered_name"}),
    "last step of late cores not run": ((STREAMED_LIF,), functools.partial(
        S.packed, "if not (bucket.latency <= cycle < bucket.latency + T):",
        "if not (bucket.latency <= cycle < bucket.latency + T - (1 if bucket.latency else 0)):"), {"neuron_window"}),
    "bias dropped in the per-cycle branch": ((STREAMED_LIF, WINDOWED_LIF), functools.partial(
        S.packed, "if bucket.bias is not None:", "if False:"), {"kernel_bias"}),
    "one arrival cycle skipped": ((SYNCHRONIZED_LIF,), functools.partial(
        S.gated, "if not own and cycle not in arrive:", "if not own and (cycle not in arrive or cycle == min(arrive)):"),
        {"window_train"}),
    "bias dropped in the gated window": ((SYNCHRONIZED_LIF,), functools.partial(
        S.gated, "if own and bucket.bias is not None:", "if False:"), {"kernel_bias"}),
    "bias on every arrival cycle": ((SYNCHRONIZED_LIF,), functools.partial(
        S.gated, "if own and bucket.bias is not None:", "if bucket.bias is not None:"), {"kernel_bias"}),
    "gated stage input in global time": ((SYNCHRONIZED_LIF,), functools.partial(
        S.gated, "local = cycle - start", "local = min(cycle, train.shape[0] - 1)"), {"window_train"}),
    "threshold of the neighbouring bucket": ((STREAMED_LIF,), functools.partial(
        S.packed, "theta = packed.theta_flat[n0:n1]", "theta = packed.theta_flat.roll(1)[n0:n1]"),
        {"kernel_threshold"}),
    "charge of twice the weights": ((STREAMED_LIF,), functools.partial(
        S.packed, 'torch.einsum("gna,bga->bgn", bucket.weights, grouped)',
        'torch.einsum("gna,bga->bgn", bucket.weights, grouped) * 2'), {"kernel_charge", "kernel_bias"}),
    "a bucket of cores never run": ((STREAMED_LIF,), functools.partial(
        S.packed, "        for bucket in packed.buckets:", "        for bucket in packed.buckets[1:]:"),
        {"unexecuted_core"}),
    "law of another core": ((VALUE,), functools.partial(
        S.valued, "law = prepared.laws[idx]", "law = prepared.laws[idx - 1]"),
        {"kernel_weight", "kernel_law", "executor_error"}),
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_a_fault_in_the_executors_code_is_named(name):
    semantics, fault, rules = FAULTS[name]
    for mine in semantics:
        named = changed = 0
        for deployment in S.deployments(mine):
            differs = S.outputs_differ(deployment, fault)
            with fault():
                result = S.executor_results(deployment)["source-names"]
            changed += differs
            named += not result.clean
            assert not result.clean or not differs, f"{mine}: an output changed and no name did"
            assert result.clean or _rules(result) & rules, (mine, _rules(result))
        assert named and changed, (mine, named, changed)


@pytest.mark.parametrize("semantics", [STREAMED_LIF, SYNCHRONIZED_LIF])
def test_a_membrane_decode_reads_the_output_neurons_own_membrane(semantics):
    """The final read of a deployment that adds each output neuron's membrane in threshold units, less the half step."""
    import mimarsinan.models.spiking.hybrid.membrane_readout as membrane_readout

    fault = S.rewritten(membrane_readout.accumulate_membrane_correction, 'neuron_states[core]["memb"][:, s0',
                        'neuron_states[core]["memb"].roll(1, dims=1)[:, s0')
    named = 0
    for deployment in S.deployments(semantics):
        decoding = S.executor(deployment, membrane_readout=True)
        results = S.executor_results(deployment, decoding)
        assert all(r.status == ESTABLISHED and not r.violation_count for r in results.values()), [
            v.text() for r in results.values() for v in r.violations]
        with S.patched((membrane_readout, "accumulate_membrane_correction", fault)):
            named += "output_name" in _rules(S.executor_results(deployment, decoding)["source-names"])
    assert named


def test_a_flow_of_another_semantics_is_named():
    """H0: a deployment declared to integrate and then emit, run by the per-cycle executor."""
    deployment = S.deployments(SYNCHRONIZED_LIF)[0]
    streamed = S.executor(S.deployments(STREAMED_LIF)[0])
    result = S.executor_results(deployment, streamed)["source-names"]
    assert "kernel_settings" in _rules(result), [v.text() for v in result.violations]


def test_a_window_started_from_another_membrane_is_named():
    deployment = S.deployments(STREAMED_LIF)[0]
    held = S.DeployedExecutor(lambda program: _precharged(S.executor(deployment).flow(program)))
    assert {"kernel_reset", "kernel_settings"} <= _rules(S.executor_results(deployment, held)["source-names"])


def _precharged(flow):
    flow.lif_membrane_init = 0.5
    return flow


def test_a_stage_the_program_does_not_hold_is_named():
    deployment = S.deployments(VALUE)[0]
    other = S.DeployedExecutor(lambda program: S.VALUE_EXECUTOR.flow(copy.deepcopy(program)))
    assert "executed_unit" in _rules(S.executor_results(deployment, other)["source-names"])


def test_a_weighted_row_that_reads_an_unused_neuron_is_named():
    """A row of a value core moved to a neuron of its producer that no placement holds: the executor reads a column
    without a neuron, which no name of the program answers."""
    for deployment in S.deployments(VALUE):
        program = copy.deepcopy(deployment.program)
        for stage in P.neural(program):
            cores = stage.hard_core_mapping.cores
            for core in cores:
                matrix = np.asarray(core.get_core_matrix())
                for row, source in enumerate(core.axon_sources):
                    free = None if source.is_input_ or source.is_off_ or source.is_always_on_ else int(
                        cores[source.core_].neurons_per_core) - int(cores[source.core_].available_neurons)
                    if free is None or free >= int(cores[source.core_].neurons_per_core) or not np.any(
                            matrix[row]):
                        continue
                    core.axon_sources[row] = SpikeSource(source.core_, free)
                    core._axon_source_spans = None
                    result = S.executor_results(deployment._replace(program=program))["source-names"]
                    assert "unnamed_source" in _rules(result), [v.text() for v in result.violations]
                    return
    pytest.fail("no weighted row that reads a core with a free neuron")


def test_a_walk_that_reads_a_producer_too_early_is_named():
    """R6: the value walk by index instead of dependency order delivers a value no core has written."""
    def by_index(sources, latencies):
        return list(range(len(latencies)))[::-1]

    for deployment in S.deployments(VALUE):
        cores = [s.hard_core_mapping.cores for s in P.neural(deployment.identity)]
        if any(any(s.kind == "core" for c in held for s in c.get_axon_source_spans()) for held in cores):
            with S.patched((value_execution, "dependency_order", by_index)):
                result = S.executor_results(deployment)["source-names"]
            assert "executor_error" in _rules(result), [v.text() for v in result.undecided]
            return
    pytest.fail("no single-pass plan with a core that reads a core")


def test_a_host_op_that_gathers_other_inputs_is_named():
    def reversed_gather(self, input_tensor, buffers, *, dtype):
        return original(self, input_tensor, buffers, dtype=dtype).flip(1)

    original = gather_plan.GatherPlan.gather
    with S.patched((gather_plan.GatherPlan, "gather", reversed_gather)):
        result = S.executor_results(S.deployments(STREAMED_LIF)[0])["source-names"]
    assert "host_read" in _rules(result), [v.text() for v in result.violations]


def test_a_program_output_read_from_another_neuron_is_named():
    deployment = S.deployments(VALUE)[0]
    moved = S.value_flow.gather_final_output_torch

    def shifted(*args, **kwargs):
        return moved(*args, **kwargs).roll(1, dims=1)

    with S.patched((S.value_flow, "gather_final_output_torch", shifted)):
        assert "output_name" in _rules(S.executor_results(deployment)["source-names"])


def test_an_operand_bank_written_transposed_is_named():
    """The operand payload: the bank's rows and columns exchanged as the executor lays its write out."""
    import mimarsinan.chip_simulation.value_run.operand_blocks as operand_blocks
    import mimarsinan.chip_simulation.value_run.operand_payloads as operand_payloads

    program, ir, declaration = U.operand()
    executor = S.VALUE_EXECUTOR
    assert P.run(program, ir, declaration, executor=executor).results["source-names"].status == ESTABLISHED
    fault = S.rewritten(operand_blocks.bank_payload, ".reshape(-1, axons, neurons)",
                        ".reshape(-1, neurons, axons).transpose(1, 2)")
    with S.patched((operand_payloads, "bank_payload", fault)):
        report = P.run(program, ir, declaration, executor=executor)
    assert "payload_cells" in _rules(report.results["source-names"]), report.results["source-names"].note


def test_an_entry_snap_left_out_is_named():
    program, ir = P.value_program()
    with S.valued("else names.entry_transform(idx, prepared.entry_transforms[idx]))",
                  "else names.entry_transform(idx, None))"):
        report = P.run(program, ir, P.decl("value_integer", accumulation={"value_census": "float64"}),
                       executor=S.VALUE_EXECUTOR)
    assert "kernel_grid" in _rules(report.results["source-names"]), report.results["source-names"].note


def test_a_comb_rotated_by_stage_position_is_named():
    """R4: under a phase-dithered encode the rotation is keyed on the neuron's channel."""
    from unit.certification.program_check import test_ir_tiling as T

    instance, constraints, arm = T._setting(7)
    ir = T._tiled_ir(instance, constraints, 7, arm)
    program = T._program_of(ir, instance, constraints)
    decl = dataclasses.replace(T._windowed(True), window=int(instance.timesteps))
    deployment = S.Deployment(instance, ir, program, P.identity_of(ir, retimed=True), decl)
    executor = S.executor(deployment, phase_dither=True, spiking_point=None)
    clean = P.run(program, ir, decl, executor=executor, identity=deployment.identity)
    assert clean.results["source-names"].status == ESTABLISHED, clean.results["source-names"].violations
    by_position = lambda _mapping, _stage, width, cached=(): torch.arange(int(width))  # noqa: E731
    with S.patched((segment_boundary, "stage_input_channels", by_position)):
        report = P.run(program, ir, decl, executor=executor, identity=deployment.identity)
    assert "encode_channel" in _rules(report.results["source-names"]), report.results["source-names"].note


# -- input slots -------------------------------------------------------------------------------------------------------
def test_a_program_of_input_slots_runs_every_slot_in_one_batch():
    from unit.certification.program_check import test_slot_forms as F
    from unit.mapping.pipelined_multiplexing import vehicles as V

    program, slots = F._built(3, True, 2), 2
    decl = U.value_decl(V.cores(3))
    report = P.run(program, F._block().ir, decl, executor=S.VALUE_EXECUTOR)
    result = report.results["source-names"]
    assert result.status == ESTABLISHED, [v.text() for v in result.violations]
    assert report.counts["names_rows_deployment"] == slots * IMAGES
    runs = S.value_flow.input_slot_runs

    def contiguous(stages, batch):
        """Input slot ``b`` handed the ``b``-th part of the batch, not the inputs ``k`` with ``k mod B = b``."""
        held = runs(stages, batch)
        each = batch // len(held)
        return held if held[0][0] is None else [(b, list(range(b * each, (b + 1) * each))) for b, _ in held]

    with S.patched((S.value_flow, "input_slot_runs", contiguous)):
        broken = P.run(program, F._block().ir, decl, executor=S.VALUE_EXECUTOR).results["source-names"]
    assert "input_rows" in _rules(broken), [v.text() for v in broken.violations]
