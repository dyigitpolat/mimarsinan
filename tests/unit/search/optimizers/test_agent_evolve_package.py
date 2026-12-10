"""The AgentEvolve 1.0 bridge: typed ladders, registry cards, identity, and one run over the bridge."""

from __future__ import annotations

import json

import pytest

from mimarsinan.search.optimizers.agent_evolve_package import (
    AgentEvolvePackageOptimizer, Ladder, ObjectiveCard, TypedSpace, ladder_from_registry, registry_card)
from mimarsinan.search.optimizers.agent_evolve_package.optimizer import BridgeError
from mimarsinan.search.problem import CandidateInfeasibleError, ValidationResult


def _space(seeds=()):
    return TypedSpace(
        ladders=(Ladder("a", (1, 2, 3, 4), "first knob"),
                 Ladder("mode", (False, True), "switch"),
                 Ladder("b", (8, 16, 32), "only under mode", relevant_when=("mode", (True,)))),
        objectives=(ObjectiveCard("cost", "min", "the cost", "uJ"), ObjectiveCard("gain", "max", "the gain")),
        fixed={"K": 64}, prose="A toy space.", evaluation="Prices the toy.", seeds=seeds)


def test_identity_drops_irrelevant_loci():
    s = _space()
    assert s.identity({"a": 1, "mode": False, "b": 8}) == s.identity({"a": 1, "mode": False, "b": 32})
    assert s.identity({"a": 1, "mode": True, "b": 8}) != s.identity({"a": 1, "mode": True, "b": 32})


def test_check_refuses_off_ladder_values_by_name():
    with pytest.raises(ValueError, match="'a'"):
        _space().check({"a": 5, "mode": False, "b": 8})
    with pytest.raises(ValueError, match="seed|'b'|missing"):
        _space(seeds=({"a": 1, "mode": True},))


def test_spec_carries_cards_units_and_relevance():
    spec = _space().to_spec()
    b = [lad for lad in spec["ladders"] if lad["name"] == "b"][0]
    assert b["relevant_when"] == ["mode", [True]] and "Relevant only while mode" in b["description"]
    assert spec["objectives"][0]["description"] == "the cost [uJ]"
    assert spec["fixed"] == {"K": 64}


def test_registry_card_reads_doc_effect_and_decision_class():
    card = registry_card("allow_coalescing")
    assert "allow_coalescing" in card and "cost_only" in card
    lad = ladder_from_registry("position_multiplexing", (False, True))
    assert "Position Multiplexing" in lad.card()
    with pytest.raises(KeyError, match="not a registry key"):
        registry_card("no_such_key_anywhere")


class ToyProblem:
    """cost = a * (b if mode else 40), gain = a; a = 4 is refused by the evaluator; a = 3 with mode off by
    validation; constraint: cost <= 100 (graded)."""

    objectives = ()

    def __init__(self):
        self.calls = []

    def validate_detailed(self, c):
        if c["a"] == 3 and not c["mode"]:
            return ValidationResult(False, "a = 3 needs mode on; turn mode on", "constraint")
        return ValidationResult(True)

    def evaluate(self, c):
        self.calls.append(dict(c))
        if c["a"] == 4:
            raise CandidateInfeasibleError("ToyRefusal: a = 4 does not fit; use a <= 3")
        return {"cost": float(c["a"] * (c["b"] if c["mode"] else 40)), "gain": float(c["a"])}

    def constraint_violation(self, c):
        if c["a"] == 4:
            return 1.0
        cost = c["a"] * (c["b"] if c["mode"] else 40)
        return max(0.0, cost - 100.0)

    def violation_terms(self, c):
        v = self.constraint_violation(c)
        return {"cost_over_100": v} if v else {}

    def meta(self, c):
        return {"terms": {"a": c["a"]}}


def test_the_interpreter_and_source_default_to_the_environment(monkeypatch, tmp_path):
    opt = AgentEvolvePackageOptimizer(space=_space(), budget=1, out_dir=str(tmp_path))
    monkeypatch.delenv("AGENT_EVOLVE_PYTHON", raising=False)
    with pytest.raises(BridgeError, match="AGENT_EVOLVE_PYTHON"):
        opt._command("spec.json", 3)
    monkeypatch.setenv("AGENT_EVOLVE_PYTHON", "/opt/pkg/bin/python")
    monkeypatch.setenv("AGENT_EVOLVE_SRC", "/opt/pkg/src")
    assert opt._command("spec.json", 3)[0] == "/opt/pkg/bin/python"
    assert opt._env()["PYTHONPATH"] == "/opt/pkg/src"
    named = AgentEvolvePackageOptimizer(space=_space(), budget=1, out_dir=str(tmp_path), python="/named/python",
                                        package_src="/named/src")
    assert named._command("spec.json", 3)[0] == "/named/python" and named._env()["PYTHONPATH"] == "/named/src"


def test_bridge_runs_the_package_and_charges_distinct_evaluations(tmp_path, agent_evolve_package):
    python, package_src = agent_evolve_package
    problem = ToyProblem()
    journal = tmp_path / "journal.jsonl"
    opt = AgentEvolvePackageOptimizer(
        space=_space(seeds=({"a": 1, "mode": False, "b": 8},)), budget=6, out_dir=str(tmp_path / "run"),
        seed=0, python=python, package_src=package_src, v100_config={"agent": False, "authored": False},
        journal_path=str(journal), verbose=False)
    result = opt.optimize(problem)
    rows = [json.loads(x) for x in journal.read_text().splitlines()]
    assert len(rows) == len(problem.calls) <= 6
    keys = [json.dumps(r["design"], sort_keys=True) for r in rows]
    assert len(set(keys)) == len(keys)                      # distinct designs only
    assert all(c["K"] == 64 for c in problem.calls)         # the run's fixed values reach the evaluator
    assert rows[0]["design"] == {"a": 1, "mode": False}     # the seed is charged first, irrelevant loci dropped
    assert all(not (c["a"] == 3 and not c["mode"]) for c in problem.calls)  # validation is never charged
    refused = [r for r in rows if r["verdict"] == "refused"]
    assert all("ToyRefusal" in r["message"] for r in refused)
    assert all({"source", "wall_s", "violation", "cost_terms"} <= set(r) for r in rows)
    assert result.pareto_front and all(not c.metadata["violation"] for c in result.pareto_front)
