"""The strict result: a deployment is called exact only where every condition holds for every input. The IR at unbounded
geometry has to be given, the single-pass plan to equal the IR, the executor to run on source names, and every host op
to be evaluated one sample at a time; the record prints what is trusted."""

from __future__ import annotations

import copy
import dataclasses
import functools
import json

import numpy as np
import pytest

from mimarsinan.certification.program_check.report.assumptions import ASSUMED, TRUSTED
from mimarsinan.certification.program_check.report import ASSUMED_CONDITION, ESTABLISHED, VERIFIED
from mimarsinan.certification.randomized import runner as R
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.instance import (
    STREAMED_LIF, SYNCHRONIZED_LIF, SYNCHRONIZED_TTFS, VALUE, WINDOWED_LIF,
)
from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S
from unit.certification.program_check import unit_vehicles as U


@functools.lru_cache(maxsize=None)
def _untiled(semantics: str, index: int, per_sample: bool):
    """The IR at unbounded geometry of a deployment, its host ops evaluated as the deployment's."""
    deployment = S.deployments(semantics)[index]
    ir = R.reference(deployment.instance, ARMS["on"]).ir
    declare_host_kernel_evaluation(ir, PER_SAMPLE if per_sample else None)
    return ir


def _per_sample(deployment):
    held = copy.deepcopy(deployment)
    for ir_or_program in (held.ir, held.program, held.identity):
        ops = ir_or_program.get_compute_ops()
        for op in ops:
            op.params["host_kernel_evaluation"] = PER_SAMPLE
    return held


def _check(semantics: str, index: int = 0, *, untiled: bool = True, executor: bool = True, per_sample: bool = True,
           deployment=None):
    mine = deployment or S.deployments(semantics)[index]
    mine = _per_sample(mine) if per_sample else mine
    with S.without_relays():
        return P.run(mine.program, mine.ir, mine.declaration, identity=mine.identity,
                     unbounded_ir=_untiled(semantics, index, per_sample) if untiled else None,
                     executor=S.executor(mine) if executor else None)


@pytest.mark.parametrize("semantics", S.COVERED)
def test_a_clean_deployment_is_verified_for_every_input(semantics):
    report = _check(semantics)
    assert report.verified_for_every_input("theorem1"), report.open_reasons("theorem1")
    assert report.theorem1 == (f"{VERIFIED} against the IR at unbounded geometry; trusted: "
                               + ", ".join(t.name for t in TRUSTED))
    record = report.certificate_records()[0]
    detail = json.loads(record["detail"])
    assert record["passed"] and detail["open"] == [] and detail["assumed"] == []
    assert detail["trusted"] == ["integer semantics", "numerical library", "host library", "check code"]
    saved = report.to_dict()
    assert saved["verified_for_every_input"]["theorem1"] and [t["name"] for t in saved["trusted"]] == detail["trusted"]


@pytest.mark.parametrize("missing, named", [
    (dict(untiled=False), "ir-tiling assumed"), (dict(executor=False), "source-names assumed"),
    (dict(per_sample=False), "host-per-sample assumed")])
def test_no_exact_result_while_a_condition_is_open(missing, named):
    report = _check(STREAMED_LIF, **missing)
    assert report.established("theorem1") and not report.verified_for_every_input("theorem1")
    assert named in report.open_reasons("theorem1")
    record = report.certificate_records()[0]
    assert not record["passed"] and named in json.loads(record["detail"])["open"]
    assert "assumed: " in report.theorem1 and "tested by the sampled run" in report.theorem1


@pytest.mark.parametrize("semantics", [SYNCHRONIZED_TTFS])
def test_a_semantics_without_a_names_run_is_never_exact(semantics):
    report = _check(semantics)
    assert report.established("theorem1") and not report.verified_for_every_input("theorem1")
    assert report.results["source-names"].status == ASSUMED_CONDITION


def test_a_tiling_that_drops_one_weight_is_no_exact_result_without_the_untiled_ir_and_fails_with_it():
    """A referee's counterexample: the tiling drops one weight before both builders read the IR, so the deployment
    equals its single-pass plan. Without the untiled IR the program conditions hold and the result is not exact."""
    seen = 0
    for index, clean in enumerate(S.deployments(STREAMED_LIF)):
        ir = copy.deepcopy(clean.ir)
        node = next((n for n in ir.get_neural_cores() if n.core_matrix is not None and np.any(n.core_matrix)), None)
        if node is None:
            continue
        node.core_matrix = np.array(node.core_matrix, dtype=np.float64)
        row, column = (int(v) for v in np.argwhere(node.core_matrix)[0])
        node.core_matrix[row, column] = 0.0
        identity = P.identity_of(ir)
        broken = clean._replace(ir=ir, program=identity, identity=P.identity_of(ir))
        blind, given = (_check(STREAMED_LIF, index, untiled=untiled, deployment=broken) for untiled in (False, True))
        assert blind.established("theorem1") and not blind.verified_for_every_input("theorem1")
        assert not blind.certificate_records()[0]["passed"]
        assert given.theorem1.startswith("failed") and "ir-tiling" in given.theorem1
        seen += 1
    assert seen >= 3


def test_an_operand_payload_is_bounded_by_the_laws_of_the_cores_it_copies():
    """The write hands its producers' codes on: their law's range is the payload's. A wider law, or a bank of fewer
    bits, leaves the width to the sampled operand certificate."""
    program, ir, declaration = U.operand()
    held = P.run(program, ir, declaration)
    assert held.results["payload-width"].status == ESTABLISHED and held.results["payload-width"].checked
    assert "operand payload width" not in [a.name for a in held.assumed("theorem1")]
    narrow = copy.deepcopy(program)
    narrow.dynamic_bank_bindings = {b: dataclasses.replace(v, payload_bits=v.payload_bits - 1)
                                    for b, v in program.dynamic_bank_bindings.items()}
    report = P.run(narrow, ir, declaration)
    assert report.results["payload-width"].status == ASSUMED_CONDITION
    assert "operand payload width assumed" in report.open_reasons("theorem1")


def test_every_assumed_clause_has_the_condition_that_discharges_it():
    report = _check(VALUE)
    for clause in ASSUMED:
        assert clause.discharged_by in report.results, clause.name
    for name in ("source-names", "value-flow", "kernels", "identity-ir", "ir-tiling", "host-per-sample"):
        assert any(clause.discharged_by == name for clause in ASSUMED), name


def test_a_window_executor_and_a_gated_one_reach_the_same_strict_result():
    for semantics in (WINDOWED_LIF, SYNCHRONIZED_LIF):
        for index in range(3):
            report = _check(semantics, index)
            assert report.verified_for_every_input("theorem1"), (semantics, index, report.open_reasons("theorem1"))
            assert report.results["kernels"].status == ESTABLISHED
