"""The findings that leave a condition open: the check met an element it cannot read or compare, so it found neither that
the condition holds nor that it is violated (``UNDECIDED_RULES``, with the reason of each).

Every other named rule names a place where the program, the single-pass plan or an executor departs from what the
condition demands: the condition is violated. Only a violated condition of Theorem 1 rejects a deployment
(``rejection``). An open one leaves it to the sampled run."""

from __future__ import annotations

from typing import Dict, Tuple

Rule = Tuple[str, str]
#: Every rule of a condition.
ALL: Tuple[str, ...] = ("*",)

UNDECIDED_RULES: Dict[Rule, str] = {
    ("tiles", "host_op_unread"): "a host op holds a parameter without an equality of values",
    ("identity-ir", "host_op_unread"): "a host op holds a parameter without an equality of values",
    ("ir-tiling", "host_op_unread"): "a host op holds a parameter without an equality of values",
    ("H8", "input_range"): "no producer law and no boundary grid states the range of an input",
    ("H8", "backend_bound"): "the theorem speaks of the golden model, and another backend's own comparison reads its sums",
    ("H10", "undeclared_pool"): "without a declared core type there is no pool to read the pinned cores on",
    ("H10", "undeclared_core"): "a core decomposes into no declared core type, or into several ways",
    ("R4", "multi_home_unit"): "no one unit of the single-pass plan states the slice kinds of such a unit",
    ("ir-tiling", "reference_geometry"): "the IR given as the reference is no IR at unbounded geometry",
    ("ir-tiling", "unkeyed_neuron"): "a neuron without an identity has no counterpart to compare it with",
    ("ir-tiling", "partial_sum_group"): "the comparison does not reassemble a fan-in held in shares",
    ("ir-tiling", "timing_derivation"): "the start steps of the IR at unbounded geometry are not derived",
    ("source-names", "executor_error"): "the run on source names stopped",
    ("value-flow", "undeclared_operation"): "whether one run speaks for every input is not shown",
    ("value-flow", "run_error"): "the recorded run stopped",
    ("kernels", "update_lattice"): "off the half integers the integer rule names no spikes to compare with",
    ("kernels", "visit_range"): "an axon can deliver more events in a step than the check runs",
    ("kernels", "unread_operation"): "whether an operation computes each neuron and image apart is not known",
    ("kernels", "kernel_error"): "the enumeration of a kernel stopped",
}

#: The rules of the same condition that compare nothing sound beside such a finding: a reference that is not one, a
#: neuron without an identity (its readers read an unnamed source) and a fan-in in shares leave every comparison of the
#: two IRs open, an underived start step the start steps alone.
LEFT_OPEN: Dict[Rule, Tuple[str, ...]] = {
    ("ir-tiling", "reference_geometry"): ALL,
    ("ir-tiling", "unkeyed_neuron"): ALL,
    ("ir-tiling", "partial_sum_group"): ALL,
    ("ir-tiling", "timing_derivation"): ("executed_latency",),
}


def left_open(condition: str, undecided: Tuple[str, ...], rule: str) -> bool:
    """Whether a finding by ``rule`` rests on what one of the condition's ``undecided`` rules says is not readable."""
    return any(rule in held or held == ALL for held in (LEFT_OPEN.get((condition, name), ()) for name in undecided))
