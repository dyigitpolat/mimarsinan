"""[W15] The static check's report: one result per condition of the condition map, Theorem 1 and Proposition 2 read
separately, the executor code clauses and reference assumptions each verdict rests on (``ASSUMED``), the walls, and
the two certificate records the deployment record carries beside the sampled run's.

A passing verdict reads ``established on the program against the IR at the declared geometry; assumed: ...``: every
program condition and every statically checkable executor condition holds for every input, relative to the identity
program of the IR at the declared geometry; the clauses named after ``assumed`` are properties of the executors' code
(or of the reference) that the check does not read, so the sampled run tests them. Given the IR at unbounded geometry,
the ``ir-tiling`` condition (E1 F1) compares the two IRs per neuron; where it holds, the verdict reads ``against the IR
at unbounded geometry`` (Theorem 1's identity program) and no longer assumes the IR tiling, but assumes the
``neuron-keyed identity builder`` (the step from two IRs equal per neuron to two identity programs equal per neuron).
Under a phase-dithered encode the verdict also assumes the ``dithered encode`` executor clause.

The strict result reads ``verified for every input against the IR at unbounded geometry; trusted: ...``: every condition
holds, the executor's own run on source names, the record of its operations on values and the enumeration of its kernels
discharge every executor clause, the single-pass plan equals the IR core by core, and every host op runs one sample at
a time. Only that result is a certificate record's ``passed``; ``open`` names what keeps a deployment from it.

A finding is of one of two kinds, kept apart in every field. ``violations`` name a place where the condition does not hold
(status ``failed``): a violated condition of Theorem 1 rejects the deployment (``rejection``). ``undecided`` names an
element the check could not read or compare (status ``undecided``, the rules of ``report.undecided``): nothing is known
of the condition there, so the deployment stays with the sampled run, as with a condition assumed or not static."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mimarsinan.certification.program_check.report.assumptions import (
    ALWAYS, ASSUMED as ASSUMED, DITHERED_LISTED, LAWS_LISTED, LEAK_LISTED, OPERAND_LISTED, P2, T1, TRUSTED,
    UNBOUNDED_LISTED, Assumption as Assumption,
)
from mimarsinan.certification.program_check.report.undecided import UNDECIDED_RULES as UNDECIDED_RULES, left_open
from mimarsinan.deployment_record.schema import CertificateRecord

#: A condition's status. ``not_required``: the semantics does not need it (Lemma 5 binds timing only under timed
#: semantics); ``vacuous``: the program holds no element it constrains; ``not_static``: no input-independent
#: predicate implies it, so it stays with the sampled run, named.
ESTABLISHED, FAILED, NOT_REQUIRED, VACUOUS, NOT_STATIC = "established", "failed", "not_required", "vacuous", "not_static"
#: A reference condition the check was given no element to read for (``ir-tiling`` without the IR at unbounded
#: geometry): the verdict keeps the assumption it would discharge.
ASSUMED_CONDITION = "assumed"
#: A predicate met an element it could not read or compare, and found no violation: the condition is open.
UNDECIDED = "undecided"
#: The statuses ``exact_match_fraction`` counts as held. An assumed condition passes the verdict, whose text names its
#: assumption, but is never counted as held; the records list it apart (``assumed_conditions``).
HELD = (ESTABLISHED, NOT_REQUIRED, VACUOUS)
ESTABLISHED_ON_PROGRAM = "established on the program"
VERIFIED = "verified for every input"
REFERENCE = "the IR at the declared geometry"
UNBOUNDED_REFERENCE = "the IR at unbounded geometry"
#: How many violations a result keeps in full, beside the first of every rule (the count is always exact).
KEPT_VIOLATIONS = 8


@dataclass(frozen=True)
class Violation:
    """One finding of a predicate: the condition, the named rule, where in the program, and what differs. A finding by a
    rule of ``UNDECIDED_RULES`` states that the check could not read or compare there, not that the condition is violated."""

    condition: str
    rule: str
    where: str
    detail: str

    def text(self) -> str:
        return f"[{self.condition} {self.rule}] {self.where}: {self.detail}"


@dataclass
class ConditionResult:
    """One condition's outcome over a program: its status, a note (why not required, vacuous or not static, or what
    was established), the elements checked, its violations and, apart, its undecided findings (each kept up to
    ``KEPT_VIOLATIONS``, and the first of every rule)."""

    condition: str
    status: str
    note: str = ""
    checked: int = 0
    violations: List[Violation] = field(default_factory=list)
    violation_count: int = 0
    undecided: List[Violation] = field(default_factory=list)
    undecided_count: int = 0
    #: Findings per named rule, exact as the two counts are.
    found: Dict[str, int] = field(default_factory=dict)

    def add(self, violation: Violation) -> None:
        """One finding, under its kind."""
        open_ = (violation.condition, violation.rule) in UNDECIDED_RULES
        self._count(violation.rule, 1, open_)
        kept = self.undecided if open_ else self.violations
        if len(kept) < KEPT_VIOLATIONS or all(v.rule != violation.rule for v in kept):
            kept.append(violation)

    def _count(self, rule: str, count: int, open_: bool) -> None:
        self.found[rule] = self.found.get(rule, 0) + count
        if open_:
            self.undecided_count += count
        else:
            self.violation_count += count

    def absorb(self, part: "ConditionResult", label: str = "") -> None:
        """The elements checked and the findings of ``part``, each named with ``label``."""
        self.checked += part.checked
        for finding in part.violations + part.undecided:
            self.add(replace(finding, where=label + finding.where))
        kept = Counter(v.rule for v in part.violations + part.undecided)
        for rule, count in part.found.items():
            self._count(rule, count - kept[rule], (part.condition, rule) in UNDECIDED_RULES)

    @property
    def clean(self) -> bool:
        """No finding of either kind."""
        return not self.violation_count and not self.undecided_count

    def settle(self) -> None:
        """Move the violations that rest on an undecided finding (``left_open``) to the undecided ones."""
        rules = tuple(sorted({v.rule for v in self.undecided}))
        resting = [v for v in self.violations if left_open(self.condition, rules, v.rule)]
        self.violations = [v for v in self.violations if v not in resting]
        self.undecided += resting
        moved = sum(self.found[rule] for rule in {v.rule for v in resting})
        self.violation_count, self.undecided_count = self.violation_count - moved, self.undecided_count + moved

    def undecided_text(self) -> str:
        """The undecided rules with their reasons."""
        rules = sorted({v.rule for v in self.undecided if (self.condition, v.rule) in UNDECIDED_RULES})
        return "; ".join(f"{rule}: {UNDECIDED_RULES[(self.condition, rule)]}" for rule in rules)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        for kind in ("violations", "undecided"):
            out[kind] = [asdict(v) for v in getattr(self, kind)]
        return out


@dataclass(frozen=True)
class ConditionSpec:
    """A row of the condition map: the theorem it serves, its kind (deployment, program, executor, network), and,
    when no static predicate implies it, why (it then stays with the sampled run)."""

    condition: str
    theorem: str
    kind: str
    statement: str
    not_static_reason: str = ""


@dataclass
class StaticCheckReport:
    """Every condition's result, the verdicts, the unknown and unread program forms and the walls."""

    semantics: str
    in_scope: bool
    scope_note: str
    results: Dict[str, ConditionResult]
    specs: Tuple[ConditionSpec, ...]
    unknown_forms: List[Violation] = field(default_factory=list)
    unread_forms: List[Violation] = field(default_factory=list)
    wall_s: float = 0.0
    compile_wall_s: Optional[float] = None
    counts: Dict[str, Any] = field(default_factory=dict)
    proposition2_note: str = ""
    dithered_encode: bool = False
    #: What the check's identity program executes (``unbounded.latency.IdentityFacts``), so ``ir-tiling`` can run
    #: after the program is freed; no record carries it.
    identity_facts: Optional[Any] = None
    #: [N2] The program holds operand banks (its verdicts assume the ``operand payload`` clause).
    operand_banks: bool = False
    #: The deployment declares a membrane leak.
    membrane_leak: bool = False

    def _listed(self, a: Assumption) -> bool:
        return {ALWAYS: True, UNBOUNDED_LISTED: self.reference == UNBOUNDED_REFERENCE, DITHERED_LISTED: self.dithered_encode,
                OPERAND_LISTED: self.operand_banks, LEAK_LISTED: self.membrane_leak,
                LAWS_LISTED: "laws" in self.results and self.results["laws"].status != NOT_REQUIRED}[a.listed_when]

    def assumed(self, theorem: str) -> List[Assumption]:
        """The clauses ``theorem``'s verdict rests on: every listed assumption but one its discharging condition
        established."""
        return [a for a in ASSUMED if theorem in a.theorems and self._listed(a) and not (
            a.discharged_by and a.discharged_by in self.results
            and self.results[a.discharged_by].status in (ESTABLISHED, VACUOUS))]

    def conditions_of(self, theorem: str) -> List[str]:
        return [s.condition for s in self.specs
                if s.theorem == theorem or (theorem == P2 and s.kind in ("executor", "reference"))]

    def open_reasons(self, theorem: str) -> List[str]:
        """What keeps ``theorem`` from holding for every input: each condition neither held nor vacuous, and each
        clause still assumed. Empty: the deployment is verified for every input, on what ``TRUSTED`` names."""
        if not self.in_scope:
            return [self.scope_note]
        if theorem == P2 and self.proposition2_note:
            return [self.proposition2_note]
        forms = [v.rule for v in self.unknown_forms + self.unread_forms]
        held = [f"{c} {self.results[c].status}" + (f" ({self.results[c].undecided_text()})" if
                                                   self.results[c].status == UNDECIDED else "")
                for c in self.conditions_of(theorem) if self.results[c].status not in HELD]
        return forms + held + [f"{a.name} assumed" for a in self.assumed(theorem)]

    def verified_for_every_input(self, theorem: str) -> bool:
        """The strict result: the only one that calls a deployment bit-exact."""
        return not self.open_reasons(theorem)

    @property
    def reference(self) -> str:
        """The identity program the verdict is relative to: the IR at unbounded geometry where ``ir-tiling`` holds."""
        tiling = self.results.get("ir-tiling")
        return UNBOUNDED_REFERENCE if tiling is not None and tiling.status == ESTABLISHED else REFERENCE

    def _verdict(self, theorem: str) -> str:
        if not self.in_scope:
            return f"outside_scope: {self.scope_note}"
        mine = self.conditions_of(theorem)
        failed = [c for c in mine if self.results[c].status == FAILED]
        if failed:
            return "failed: " + ", ".join(failed)
        if self.unknown_forms:
            return "undecided: unknown program form " + ", ".join(sorted({v.rule for v in self.unknown_forms}))
        if self.unread_forms:
            return "undecided: unread program form " + ", ".join(sorted({v.rule for v in self.unread_forms}))
        undecided = [f"{c} ({self.results[c].undecided_text()})" for c in mine if self.results[c].status == UNDECIDED]
        if undecided:
            return "undecided: " + ", ".join(undecided)
        if self.verified_for_every_input(theorem):
            return f"{VERIFIED} against {self.reference}; trusted: " + ", ".join(t.name for t in TRUSTED)
        clauses = [a.name for a in self.assumed(theorem)]
        assumed = "assumed: " + ", ".join(clauses) + " (tested by the sampled run)" if clauses else "no clause assumed"
        open_ = [c for c in mine if self.results[c].status == NOT_STATIC]
        if open_:
            return "conditional: " + ", ".join(open_) + " stay with the sampled run; " + assumed
        return f"{ESTABLISHED_ON_PROGRAM} against {self.reference}; {assumed}"

    @property
    def theorem1(self) -> str:
        return self._verdict(T1)

    @property
    def proposition2(self) -> str:
        if self.in_scope and self.proposition2_note:
            return self.proposition2_note
        return self._verdict(P2)

    def established(self, theorem: str) -> bool:
        """Every condition of ``theorem`` that reads the program holds; clauses on executor code may still be assumed
        (``verified_for_every_input`` is the strict result)."""
        verdict = self.theorem1 if theorem == T1 else self.proposition2
        return verdict.startswith((ESTABLISHED_ON_PROGRAM, VERIFIED))

    def violated(self, theorem: str) -> List[str]:
        """The conditions of ``theorem`` that the check found violated, those it needs of the executor and the reference
        included; empty outside the theorem's scope, where no condition is claimed."""
        return [c for c in self.conditions_of(theorem) if self.in_scope and self.results[c].status == FAILED]

    def failures_by_condition(self) -> Dict[str, int]:
        """The violations found, per failed condition."""
        return {c: r.violation_count for c, r in self.results.items() if r.status == FAILED}

    def undecided_by_condition(self) -> Dict[str, int]:
        """The findings that leave a condition open, per condition, and the program forms the check cannot read."""
        out = {c: r.undecided_count for c, r in self.results.items() if r.undecided_count and r.status != NOT_REQUIRED}
        if self.unknown_forms:
            out["unknown_form"] = len(self.unknown_forms)
        if self.unread_forms:
            out["unread_form"] = len(self.unread_forms)
        return out

    def summary(self) -> str:
        walls = f"check {self.wall_s:.3f} s" + (
            f" against compile {self.compile_wall_s:.3f} s" if self.compile_wall_s is not None else
            f" (mapping {self.counts.get('compile_source', 'unpriced')})")
        statuses = ", ".join(f"{c} {r.status}" for c, r in self.results.items()) + "".join(
            f"; {held['neurons']} neuron(s) without a path to an observed value stand in the {label} IR only, first "
            f"{held['first']}" for label, held in self.counts.get("unobserved_neurons_of_one_ir", {}).items())
        return (f"[StaticProgramCheck] {self.semantics}: Theorem 1 {self.theorem1}; Proposition 2 "
                f"{self.proposition2}; {walls}; {statuses}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "semantics": self.semantics, "in_scope": self.in_scope, "scope_note": self.scope_note,
            "theorem1": self.theorem1, "proposition2": self.proposition2, "reference": self.reference,
            "failures_by_condition": self.failures_by_condition(),
            "undecided_by_condition": self.undecided_by_condition(),
            "violated": {t: self.violated(t) for t in (T1, P2)},
            "conditions": {c: r.to_dict() for c, r in self.results.items()},
            "condition_map": [asdict(s) for s in self.specs],
            "assumed": [dict(asdict(a), theorems=list(a.theorems)) for a in ASSUMED
                        if a in self.assumed(T1) or a in self.assumed(P2)],
            "verified_for_every_input": {t: self.verified_for_every_input(t) for t in (T1, P2)},
            "open": {t: self.open_reasons(t) for t in (T1, P2)}, "trusted": [asdict(t) for t in TRUSTED],
            "unknown_forms": [asdict(v) for v in self.unknown_forms],
            "unread_forms": [asdict(v) for v in self.unread_forms],
            "wall_s": self.wall_s, "compile_wall_s": self.compile_wall_s, "counts": dict(self.counts),
        }

    def certificate_records(self) -> List[Dict[str, Any]]:
        """Two records beside the sampled run's, Theorem 1 and Proposition 2 apart: input-independent, so no neuron
        window is compared; ``passed`` is the strict result (``verified_for_every_input``), never a verdict that still
        assumes a clause; ``exact_match_fraction`` is the share of the theorem's conditions held (``HELD``; an assumed
        condition is listed apart in ``assumed_conditions``); ``detail`` names what stays open and what is trusted."""
        out = []
        for theorem, verdict in ((T1, self.theorem1), (P2, self.proposition2)):
            mine = [s.condition for s in self.specs if s.theorem == theorem or (theorem == P2 and s.kind == "reference")]
            held = sum(self.results[c].status in HELD for c in mine)
            detail = json.dumps({
                "verdict": verdict, "semantics": self.semantics, "wall_s": round(self.wall_s, 6),
                "compile_wall_s": None if self.compile_wall_s is None else round(self.compile_wall_s, 6),
                "compile_source": self.counts.get("compile_source"), "reference": self.reference,
                "unobserved_neurons_of_one_ir": self.counts.get("unobserved_neurons_of_one_ir", {}),
                "assumed": [a.name for a in self.assumed(theorem)], "open": self.open_reasons(theorem),
                "trusted": [t.name for t in TRUSTED],
                "assumed_conditions": [c for c in mine if self.results[c].status == ASSUMED_CONDITION],
                "conditions": {c: self.results[c].status for c in mine},
                "failures": {c: n for c, n in self.failures_by_condition().items() if c in mine},
                "undecided": {c: n for c, n in self.undecided_by_condition().items()
                              if c in mine or c in ("unknown_form", "unread_form")},
            }, sort_keys=True)
            out.append(CertificateRecord(
                name=f"static_program_check_{theorem}", backend="static",
                passed=self.verified_for_every_input(theorem),
                neuron_windows_compared=0, exact_match_fraction=held / max(1, len(mine)), max_abs_delta=0.0,
                detail=detail).to_dict())
        return out


def spec_table(specs: Sequence[ConditionSpec]) -> Mapping[str, ConditionSpec]:
    return {s.condition: s for s in specs}
