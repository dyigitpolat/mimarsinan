"""The record of an executor's operations on values (condition ``value-flow``): a clean run passes values through copies
and declared kernels only; a branch, a shape, an index or a Python number taken from a value anywhere else is named;
the listed sites that read one refuse the run or print."""

from __future__ import annotations

import ast
import functools
import inspect

import numpy as np
import pytest
import torch

import mimarsinan
from mimarsinan.certification.program_check.value_flow.recorder import recorded
from mimarsinan.certification.program_check.value_flow.sites import KERNEL_SITES, NUMBER_SITES
from mimarsinan.certification.program_check.report import ESTABLISHED
from mimarsinan.certification.randomized.instance import STREAMED_LIF, SYNCHRONIZED_LIF, VALUE
from mimarsinan.chip_simulation.value_run import value_law

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S
from unit.certification.program_check import unit_vehicles as U

ENTRY = "        inp[:, s.offset : s.offset + s.size] = buf[:, : s.size].to(dtype)\n"


def _undeclared(operation, *values) -> list:
    with recorded(*values) as recorder:
        operation(*values)
    return sorted(what for _module, _function, what in recorder.undeclared)


class TestRecorder:
    def test_copies_and_casts_are_free(self):
        x = torch.arange(6.0).reshape(2, 3)

        def moves(v):
            out = torch.zeros(4, 3)
            out[1:3] = v
            out.index_copy_(0, torch.tensor([0, 3]), v[torch.tensor([1, 0])])
            return torch.cat([out, v]).to(torch.float64).reshape(-1).clone()

        assert _undeclared(moves, x) == []

    @pytest.mark.parametrize("operation, name", [
        (lambda v: v + 1, "add"), (lambda v: v * v, "mul"), (lambda v: v @ v.T, "mm"),
        (lambda v: float(v.max()), "_local_scalar_dense"), (lambda v: bool(v[0, 0] > 1), "_local_scalar_dense"),
        (lambda v: v.nonzero(), "nonzero"), (lambda v: v.numpy(), "numpy"), (lambda v: v[0].tolist(), "tolist"),
        (lambda v: np.asarray(v), "__array__"), (lambda v: torch.zeros(9)[v[0].long()], "index indexed by a value"),
        (lambda v: torch.zeros(3, 3).index_select(0, v[0].long()), "index_select indexed by a value"),
        (lambda v: torch.equal(v, v), "equal"),
    ])
    def test_any_other_use_of_a_value_is_named(self, operation, name):
        found = _undeclared(operation, torch.arange(6.0).reshape(2, 3))
        assert any(what.split(" at line")[0] == name for what in found), found

    def test_a_tensor_no_value_reached_is_free(self):
        x = torch.ones(2)
        assert _undeclared(lambda v: float((torch.ones(3) * 2).sum()), x) == []

    def test_a_value_written_into_a_larger_tensor_marks_it(self):
        def through(v):
            held = torch.zeros(4)
            held[:2] = v
            view = held[2:]
            return float(view[0])

        assert _undeclared(through, torch.ones(2)) != []


#: Faults that let a value steer the executor: a skipped copy, a loop bound, an index.
FAULTS = {
    "a slice copied only when a value is not zero": functools.partial(
        S.assembled, ENTRY, "        if bool((buf != 0).any()):\n    " + ENTRY),
    "a slice width taken from a value": functools.partial(
        S.assembled, "buf[:, : s.size].to(dtype)", "buf[:, : max(s.size, int(buf.max()) * 0)].to(dtype)"),
    "a value read through numpy": functools.partial(
        S.assembled, "buf[:, : s.size].to(dtype)", "torch.from_numpy(buf[:, : s.size].numpy()).to(dtype)"),
}


@pytest.mark.parametrize("semantics", [STREAMED_LIF, SYNCHRONIZED_LIF, VALUE])
@pytest.mark.parametrize("name", sorted(FAULTS))
def test_a_value_that_steers_an_executor_is_named(name, semantics):
    deployment = S.deployments(semantics)[0]
    with FAULTS[name]():
        result = S.executor_results(deployment)["value-flow"]
    assert "undeclared_operation" in {v.rule for v in result.undecided} and not result.violations, result.note


SUMMING = "models/nn/activations/integer_law.py:integral_accumulator"


@pytest.mark.parametrize("name", ["static", "operand_softmax", "operand_relu"])
def test_the_summing_function_is_declared_for_static_and_for_per_sample_weights(name):
    """Every accumulator of the value executor is summed by one function, which reads a value only to refuse it: the
    matrix product of a static core, and the batched product of a core that holds a per-sample payload."""
    if name == "static":
        deployment = S.deployments(VALUE)[0]
        program, ir, declaration = deployment.program, deployment.ir, deployment.declaration
    else:
        program, ir, declaration = U.BUILDERS[name]()
    report = P.run(program, ir, declaration, executor=S.VALUE_EXECUTOR)
    result = report.results["value-flow"]
    assert result.status == ESTABLISHED, [v.text() for v in result.violations]
    assert SUMMING in report.counts["value_number_sites"]


def test_a_sum_outside_the_declared_function_is_named(monkeypatch):
    """Seeded fault: the executor sums in a function of its own, which no site declares."""
    def elsewhere(codes, weight, product, *, where):
        out = product(codes, weight)
        return out if bool(torch.equal(out, torch.round(out))) else out.round()

    monkeypatch.setattr(value_law, "integral_accumulator", elsewhere)
    deployment = S.deployments(VALUE)[0]
    result = S.executor_results(deployment)["value-flow"]
    assert "undeclared_operation" in {v.rule for v in result.undecided} and not result.violations, result.note


def test_an_executor_that_stops_on_its_own_kernels_is_named():
    deployment = S.deployments(VALUE)[0]
    with S.valued("read = run_core_law(signal, law, weight) if names is None",
                  "read = run_core_law(signal + 0.5, law, weight) if names is None"):
        result = S.executor_results(deployment)["value-flow"]
    assert "run_error" in {v.rule for v in result.undecided} and not result.violations, result.note


# -- the declared sites ------------------------------------------------------------------------------------------------
def _function(module: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((next(iter(map(str, mimarsinan.__path__))) and open(
        f"{next(iter(mimarsinan.__path__))}/{module}").read()))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def test_every_declared_site_exists():
    for module, function in list(KERNEL_SITES) + list(NUMBER_SITES):
        if function != "*":
            assert _function(module, function) is not None


def _numbers(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("bool", "float", "int")
               for n in ast.walk(node))


@pytest.mark.parametrize("site", sorted(NUMBER_SITES))
def test_a_number_read_from_a_value_only_refuses_or_prints(site):
    """Each conversion stands in the test of an ``if`` whose body raises or prints (or whose passing branch returns
    before the raise), or inside that body."""
    function = _function(*site)
    guarded = [n for n in ast.walk(function) if isinstance(n, ast.If) and _numbers(n.test)]
    assert guarded
    for branch in guarded:
        ends = branch.body[-1]
        stops = isinstance(ends, ast.Raise) or (isinstance(ends, ast.Return) and ends.value is None) or (
            isinstance(ends, ast.Expr) and isinstance(ends.value, ast.Call)
            and getattr(ends.value.func, "id", "") == "print")
        assert stops, ast.unparse(branch)
    inside = {id(n) for branch in guarded for part in [branch.test, *branch.body] for n in ast.walk(part)}
    free = [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id in ("bool", "float") and id(n) not in inside]
    assert not free, [ast.unparse(n) for n in free]


def test_the_seam_changes_no_executor_while_no_run_is_armed():
    from mimarsinan.chip_simulation.names_seam import armed_names_run

    assert armed_names_run() is None
    assert "names is None" in inspect.getsource(S.value_execution.run_neural_segment_values)
