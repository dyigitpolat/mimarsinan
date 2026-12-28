"""The rejection of a deployment whose static verification finds a violated condition of Theorem 1.

Violated and open are different results. A violated condition names a place where the plan, or the executor that runs
it, departs from the single-pass plan of the untiled IR: some input may give other outputs, whether or not the sampled
inputs do, so the deployment is refused by name. An open condition (not static, assumed, undecided, a program form that
the check cannot read) rejects nothing: the deployment stays with the sampled run.

- Only Theorem 1 rejects. Proposition 2 relates the single-pass plan to the integer network. Where one of its own
  conditions fails, every deployment still computes the outputs of the single-pass plan, which is what Theorem 1 states,
  and the accuracy is measured on the deployment.
- Outside the theorem's scope (``CheckDeclaration.scope_note``) no condition is claimed, so none rejects.
- H8 holds a bound, not a witness: a program whose largest possible sum leaves the exact range is refused, as the
  toolchain refuses a declared membrane register that cannot hold a window's largest sum."""

from __future__ import annotations

from typing import List, Optional

from mimarsinan.certification.program_check.report import StaticCheckReport, Violation
from mimarsinan.certification.program_check.report.assumptions import T1
from mimarsinan.common.refusal import ToolchainRefusal


class ViolatedConditionError(ToolchainRefusal, ValueError):
    """A deployment that violates a condition of Theorem 1: ``violations`` holds the findings that the report keeps."""

    def __init__(self, message: str, violations: List[Violation]) -> None:
        super().__init__(message)
        self.violations = violations


def theorem1_refusal(report: Optional[StaticCheckReport]) -> Optional[ViolatedConditionError]:
    """The refusal of a deployment that violates a condition of Theorem 1, or None. It states the condition, the named
    rule and the place in the program of the first finding, and how many findings each violated condition has. A check
    that did not run (no report) refuses nothing."""
    own = [] if report is None else [s for s in report.specs if s.theorem == T1 and s.condition in report.violated(T1)]
    found = [v for s in own for v in report.results[s.condition].violations] if report is not None else []
    if report is None or not found:
        return None
    first = found[0]
    statement = next(s.statement for s in own if s.condition == first.condition)
    counts = ", ".join(f"{s.condition} ({report.results[s.condition].violation_count})" for s in own
                       if report.results[s.condition].violation_count)
    return ViolatedConditionError(
        f"the static verification rejects this deployment: it violates condition {first.condition} of Theorem 1, rule "
        f"{first.rule}, at {first.where}: {first.detail}. The condition: {statement}. Violated conditions with their "
        f"findings: {counts}", found)
