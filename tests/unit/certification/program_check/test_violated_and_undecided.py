"""The static verification's two kinds of findings and what Hard Core Mapping makes of them. A violated condition of
Theorem 1 rejects the deployment by name, whatever the sampled run says. A condition left open rejects nothing: the
deployment stays with the sampled run, and the reason is recorded."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from conftest import MockPipeline, default_config, make_tiny_supermodel

import mimarsinan.pipelining.pipeline_steps.mapping.hard_core_mapping_step as hcm
from mimarsinan.certification.program_check import (
    CONDITION_MAP, RULES, UNDECIDED_RULES, ViolatedConditionError, check_deployment, declaration_from_config,
)
from mimarsinan.certification.program_check.report import (
    ESTABLISHED, FAILED, NOT_STATIC, UNDECIDED, ConditionResult, StaticCheckReport, Violation,
)
from mimarsinan.certification.program_check.report.undecided import LEFT_OPEN
from mimarsinan.certification.program_check.same_value import compare_params
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.arms.arm import violated_plans_recorded
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.common.refusal import is_toolchain_refusal
from mimarsinan.models.spiking.serial.refusals import count_ceiling
from mimarsinan.pipelining.core import nf_scm_parity
from mimarsinan.pipelining.core.gates import static_program_gate as gate
from mimarsinan.pipelining.pipeline_steps.mapping.soft_core_mapping_step import SoftCoreMappingStep
from mimarsinan.torch_mapping.encoding_layers import mark_encoding_layers

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S
from unit.certification.program_check import test_strict_verdict as V
from unit.certification.program_check import unit_vehicles as U
from unit.deployment_record.test_deployment_record_entries import _Cache

T1 = "theorem1"
TILED = {"cores": [{"max_axons": 128, "max_neurons": 8, "count": 40}], "weight_bits": 8}


# -- the pipeline: Soft Core Mapping, then Hard Core Mapping on a tiled LIF network ------------------------------------
def _mapped(directory, monkeypatch, **config):
    """A LIF network of integer weights after Soft Core Mapping, its second layer in two tiles."""
    monkeypatch.setattr(nf_scm_parity, "assert_streamed_nf_scm_exact_or_raise", lambda *a, **k: None)
    monkeypatch.setattr(hcm, "run_hcm_mapping_metric", lambda *a, **k: 0.5)
    pipeline = MockPipeline(config=default_config(), working_directory=str(directory))
    pipeline.config.update(dict(
        spiking_family="lif", spiking_variant="streamed", cycle_accurate_lif_forward=True, thresholding_mode="<=",
        spike_generation_mode="Uniform", weight_quantization=True, onchip_majority_gate=False,
        scm_torch_sim_parity_check=False), **config)
    pipeline.cache = _Cache()
    torch.manual_seed(0)
    model = make_tiny_supermodel(hidden_layers=2)
    for perceptron in model.get_perceptrons():
        perceptron.normalization = nn.Identity()
        perceptron.set_parameter_scale(20.0)
    mark_encoding_layers(model.get_mapper_repr(), placement="subsume")
    pipeline.seed("fused_model", model, step_name="Normalization Fusion")
    pipeline.seed("model", model, step_name="Normalization Fusion")
    pipeline.seed("platform_constraints_resolved", json.loads(json.dumps(TILED)), step_name="Model Configuration")
    step = SoftCoreMappingStep(pipeline)
    step.name = "Soft Core Mapping"
    pipeline.prepare_step(step)
    step.run()
    return pipeline


def _drop_one_weight(pipeline) -> None:
    """The smallest nonzero weight of the first tile: both builders read the IR after it, so the deployment equals its
    single-pass plan."""
    tile = pipeline.cache["Soft Core Mapping.ir_graph"].get_neural_cores()[0]
    held = np.array(tile.core_matrix)
    at = np.argwhere(held)
    held[tuple(at[np.argmin(np.abs(held[tuple(at.T)]))])] = 0
    tile.core_matrix = held


def _hard_core_mapping(pipeline):
    """The step to its end: its sampled gate and its record. Returns the certificates by name."""
    step = hcm.HardCoreMappingStep(pipeline)
    step.name = "Hard Core Mapping"
    pipeline.prepare_step(step)
    step.run()
    return {c["name"]: c for c in pipeline.cache["Hard Core Mapping.deployment_record_hcm"]["certificates"]}


def _report(directory) -> dict:
    return json.loads((directory / gate.REPORT_FILENAME).read_text())


def test_a_lif_deployment_whose_tile_drops_a_weight_is_rejected_though_its_samples_agree(tmp_path, monkeypatch, capsys):
    pipeline = _mapped(tmp_path, monkeypatch)
    _drop_one_weight(pipeline)
    with pytest.raises(ViolatedConditionError) as refused:
        _hard_core_mapping(pipeline)
    text = str(refused.value)
    assert is_toolchain_refusal(refused.value) and "condition ir-tiling of Theorem 1, rule fan_in, at node" in text
    assert "0.0 against" in text and [v.rule for v in refused.value.violations] == ["fan_in"]
    assert "Hard Core Mapping.deployment_record_hcm" not in pipeline.cache
    saved = _report(tmp_path)   # written before the refusal
    assert saved["violated"][T1] == ["ir-tiling"] and saved["conditions"]["ir-tiling"]["status"] == FAILED
    # The same plan with the rejection off, as the harness runs its off arms: the sampled run agrees.
    capsys.readouterr()
    with violated_plans_recorded():
        certificates = _hard_core_mapping(pipeline)
    sampled = certificates["spike_count_streaming_twin"]
    assert sampled["passed"] and sampled["exact_match_fraction"] == 1.0 and sampled["neuron_windows_compared"] > 0
    assert not certificates["static_program_check_theorem1"]["passed"]


def test_an_open_condition_is_not_rejected_and_states_its_reason(tmp_path, monkeypatch):
    """The host's encoder runs on the batch and the reference IR is absent: two conditions stay assumed."""
    pipeline = _mapped(tmp_path, monkeypatch)
    pipeline.cache["Soft Core Mapping.ir_graph_unbounded"] = {"ir": None, "note": "ValueError: no copy of this model"}
    certificates = _hard_core_mapping(pipeline)
    static = certificates["static_program_check_theorem1"]
    assert certificates["spike_count_streaming_twin"]["passed"] and not static["passed"]
    detail = json.loads(static["detail"])
    assert {"ir-tiling assumed", "host-per-sample assumed"} <= set(detail["open"]) and detail["failures"] == {}
    assert _report(tmp_path)["violated"] == {T1: [], "proposition2": []}


def test_an_unregistered_attribute_leaves_the_run_with_its_samples(tmp_path, monkeypatch):
    pipeline = _mapped(tmp_path, monkeypatch)
    setattr(pipeline.cache["Soft Core Mapping.ir_graph"].get_neural_cores()[0], "zz_new_field", 1)
    detail = json.loads(_hard_core_mapping(pipeline)["static_program_check_theorem1"]["detail"])
    assert detail["verdict"].startswith("undecided: unknown program form") and detail["undecided"] == {"unknown_form": 1}
    assert "ir_node.zz_new_field" in detail["open"] and detail["failures"] == {}


def test_a_check_that_cannot_run_rejects_nothing_and_says_why(tmp_path, monkeypatch):
    pipeline = _mapped(tmp_path, monkeypatch)
    monkeypatch.setattr(gate.program_check, "check_deployment", lambda *a, **k: (_ for _ in ()).throw(KeyError("x")))
    detail = json.loads(_hard_core_mapping(pipeline)["static_program_check_theorem1"]["detail"])
    assert detail["verdict"].startswith("undecided: the check did not run: KeyError") and len(detail["open"]) == 1


def test_real_valued_weights_are_outside_the_theorem_and_reject_nothing(tmp_path, monkeypatch):
    """A run that quantizes no weights states no integer network: the report says so and lists no violated condition."""
    pipeline = _mapped(tmp_path, monkeypatch, weight_quantization=False)
    _drop_one_weight(pipeline)
    certificates = _hard_core_mapping(pipeline)
    verdict = json.loads(certificates["static_program_check_theorem1"]["detail"])["verdict"]
    assert verdict.startswith("outside_scope: the deployment declares real-valued weights")
    assert _report(tmp_path)["violated"][T1] == []


def test_a_violated_plan_among_streamed_and_synchronized_lif_and_integer_cores():
    """One weight of one tile, both programs built from the changed IR: every semantics names the same condition."""
    for semantics in S.COVERED:
        clean = S.deployments(semantics)[1]
        ir = copy.deepcopy(clean.ir)
        node = next(n for n in ir.get_neural_cores() if n.core_matrix is not None and np.any(n.core_matrix))
        node.core_matrix = np.array(node.core_matrix, dtype=np.float64)
        node.core_matrix[tuple(np.argwhere(node.core_matrix)[0])] = 0.0
        retimed = ex.RUNS[semantics].retimed
        broken = clean._replace(ir=ir, program=P.identity_of(ir, retimed=retimed),
                                identity=P.identity_of(ir, retimed=retimed))
        with S.without_relays():
            mine, plan = (ex.run_nodes(p, clean.instance) for p in (broken.program, broken.identity))
        assert all(torch.equal(mine[k], plan[k]) for k in plan)
        with pytest.raises(ViolatedConditionError, match="ir-tiling of Theorem 1, rule fan_in"):
            gate.reject_violated_plan(V._check(semantics, 1, deployment=broken))
        gate.reject_violated_plan(V._check(semantics, 1))


# -- Proposition 2, the scope and the harness --------------------------------------------------------------------------
def _built_report(statuses, **fields):
    results = {}
    for condition, status, rule in statuses:
        results[condition] = ConditionResult(condition, status)
        if rule:
            results[condition].add(Violation(condition, rule, "unit 0", "a finding"))
    fields = {"semantics": "streamed_lif", "in_scope": True, "scope_note": "", **fields}
    return StaticCheckReport(results=results, specs=tuple(s for s in CONDITION_MAP if s.condition in results), **fields)


def test_a_failed_condition_of_proposition_2_alone_rejects_nothing():
    """It relates the single-pass plan to the network. Every deployment still equals the single-pass plan."""
    report = _built_report([("tiles", ESTABLISHED, ""), ("H8-staircase", FAILED, "off_lattice")])
    assert report.violated("proposition2") == ["H8-staircase"] and report.violated(T1) == []
    gate.reject_violated_plan(report)


def test_an_executor_condition_belongs_to_theorem_1_and_rejects():
    with pytest.raises(ViolatedConditionError, match="condition R6 of Theorem 1, rule core_cycle, at unit 0"):
        gate.reject_violated_plan(_built_report([("R6", FAILED, "core_cycle"), ("H4", NOT_STATIC, "")]))


def test_a_violation_rejects_beside_an_open_condition_and_beside_an_unread_form():
    report = _built_report([("H9", FAILED, "reads_unproduced"), ("value-flow", UNDECIDED, "run_error")],
                           unknown_forms=[Violation("forms", "stage.zz", "stage 0", "stage attribute 'zz'")])
    assert report.theorem1 == "failed: H9"
    with pytest.raises(ViolatedConditionError, match=r"Violated conditions with their findings: H9 \(1\)"):
        gate.reject_violated_plan(report)
    assert report.failures_by_condition() == {"H9": 1}
    assert report.undecided_by_condition() == {"value-flow": 1, "unknown_form": 1}


def test_outside_the_scope_of_the_theorem_no_condition_is_claimed():
    report = _built_report([("tiles", FAILED, "fan_in")], in_scope=False, scope_note="real activations")
    assert report.violated(T1) == []
    gate.reject_violated_plan(report)
    gate.reject_violated_plan(None)   # the check did not run


def test_the_harness_runs_its_off_arms_with_violations_recorded_and_its_controls_under_the_rejection():
    report = _built_report([("R1", FAILED, "pinned_latency")])
    for name in ("only/R1", "only/H5-collapse", "only/H8", "H0"):
        with ARMS[name].engaged():
            gate.reject_violated_plan(report)
        for held in (ARMS[name].control().engaged(), ARMS["on"].engaged(), contextlib.nullcontext()):
            with held, pytest.raises(ViolatedConditionError):
                gate.reject_violated_plan(report)


# -- the two kinds of findings -----------------------------------------------------------------------------------------
def test_every_undecided_rule_is_a_rule_of_its_condition_with_a_reason():
    for (condition, rule), reason in UNDECIDED_RULES.items():
        assert rule in RULES[condition] and reason, (condition, rule)
    assert set(LEFT_OPEN) <= set(UNDECIDED_RULES)


def test_a_finding_is_kept_and_counted_under_its_kind():
    result = ConditionResult("H8", ESTABLISHED)
    for k in range(12):
        result.add(Violation("H8", "input_range", f"core {k}", "undeclared"))
    result.add(Violation("H8", "accumulation_bound", "core 0", "too large"))
    assert (result.violation_count, result.undecided_count) == (1, 12) and not result.clean
    assert len(result.undecided) == 8 and [v.rule for v in result.violations] == ["accumulation_bound"]
    saved = result.to_dict()
    assert [v["rule"] for v in saved["violations"]] == ["accumulation_bound"] and len(saved["undecided"]) == 8
    merged = ConditionResult("H8", ESTABLISHED)
    merged.absorb(result, "input slot 1: ")
    assert (merged.violation_count, merged.undecided_count, merged.found) == (1, 12, result.found)
    assert all(v.where.startswith("input slot 1: ") for v in merged.violations + merged.undecided)


def test_a_finding_that_rests_on_an_unread_element_is_open_and_an_independent_one_is_not():
    def tiling(*rules):
        result = ConditionResult("ir-tiling", ESTABLISHED)
        for rule in rules:
            for _ in range(10):
                result.add(Violation("ir-tiling", rule, "node 0", "a finding"))
        result.settle()
        result.settle()   # a merged report is finalized twice
        return result.violation_count, result.undecided_count

    assert tiling("fan_in", "missing_neuron") == (20, 0)
    assert tiling("fan_in", "missing_neuron", "unkeyed_neuron") == (0, 30)
    assert tiling("fan_in", "reference_geometry") == (0, 20)
    assert tiling("fan_in", "executed_latency", "timing_derivation") == (10, 20)


class _Opaque:
    """A parameter equal to itself alone."""


def test_a_host_parameter_without_an_equality_of_values_is_open():
    def of(value):
        return {"fn": value}

    plus = functools.partial(int, 1)
    assert compare_params(of(plus), of(plus)) == (True, [])
    assert compare_params(of(plus), of(copy.deepcopy(plus))) == (True, ["fn"])
    assert compare_params(of([1, _Opaque()]), of([1, _Opaque()])) == (True, ["fn"])
    assert compare_params(of(1), of(2)) == (False, []) and compare_params(of(int), of(str)) == (False, [])
    assert compare_params(of(nn.Linear(2, 2)), of(nn.Linear(2, 2))) == (False, [])
    assert compare_params(of(1), {}) == (False, []) and compare_params(of(_Opaque()), of(1)) == (False, [])
    # On a program: the deployment, its single-pass plan and the two IRs hold copies of one parameter.
    program, ir, declaration = U.operand()
    for op in ir.get_compute_ops():
        op.params["zz_state"] = _Opaque()
    untiled = copy.deepcopy(ir)
    for held in (program, identity := P.identity_of(ir)):
        for stage in held.stages:
            if stage.kind == "compute":
                stage.compute_op = copy.copy(stage.compute_op)
                stage.compute_op.params = {**stage.compute_op.params, "zz_state": _Opaque()}
    report = P.run(program, ir, declaration, identity=identity, unbounded_ir=untiled)
    for condition in ("tiles", "ir-tiling", "identity-ir"):
        P.undecided(report, condition, "host_op_unread")
    gate.reject_violated_plan(report)


def test_the_reach_of_another_backend_leaves_h8_open():
    """The theorem speaks of the golden model. Past its own reach H8 is violated, past nevresim's it is open."""
    program, ir = P.streamed_multipass()
    golden = P.run(program, ir, P.decl("streamed_lif"))
    past = int(golden.counts["h8_charge_bound"]) + 1
    assert golden.results["H8"].status == ESTABLISHED
    from mimarsinan.certification.program_check import declaration as D

    reach = dict(D.EXACT_INTEGER_REACH)
    try:
        D.EXACT_INTEGER_REACH["int32"] = past - 1
        P.undecided(P.run(program, ir, P.decl("streamed_lif", accumulation={"hcm": "float64", "nevresim": "int32"})),
                    "H8", "backend_bound")
        report = P.run(program, ir, P.decl("streamed_lif", accumulation={"hcm": "int32"}))
        assert report.results["H8"].status == FAILED and "accumulation_bound" in report.results["H8"].found
    finally:
        D.EXACT_INTEGER_REACH.update(reach)


def test_the_charge_of_a_per_event_core_counts_every_spike_of_a_step():
    """A neuron of a per-event core may fire several times in a step, up to the count its fold refuses to pass."""
    config = {**P.gate_config(), "firing_granularity": "per_event", "firing_mode": "Novena"}
    assert declaration_from_config(P.gate_config()).spikes_per_step == 1
    declared = declaration_from_config(config)
    assert declared.spikes_per_step == count_ceiling(SomaLaw.resolve(config)) > 1
    program, ir = P.streamed_multipass()
    bounds = [int(P.run(program, ir, P.decl("streamed_lif", spikes_per_step=k)).counts["h8_charge_bound"])
              for k in (1, 2, 3)]
    assert bounds[2] - bounds[1] == bounds[1] - bounds[0] > 0


def test_a_spiking_run_without_quantized_weights_is_outside_the_scope():
    config = P.gate_config()
    of = lambda **changes: gate.real_weights(SimpleNamespace(config={**config, **changes}))  # noqa: E731
    assert not of() and of(weight_quantization=False)
    assert not of(weight_quantization=False, core_semantics="mvm")
    assert declaration_from_config(config).in_scope
    real = declaration_from_config(config, real_weights=True)
    assert not real.in_scope and "real-valued weights" in real.scope_note
    program, ir = P.streamed_multipass()
    report = check_deployment(program, ir_graph=ir, declaration=dataclasses.replace(P.decl("streamed_lif"),
                                                                                  real_weights=True))
    assert report.theorem1.startswith("outside_scope: ") and report.open_reasons(T1) == [real.scope_note]
