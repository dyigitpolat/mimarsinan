"""AgentEvolve 1.0 as a toolchain search backend: a thin bridge to the package's own entry point.

The backend starts ``runner.py`` with the interpreter of an environment where the package is importable (the package
pins its own pydantic-ai, so it does not share the toolchain's environment) and serves its requests from the
toolchain's ``SearchProblem``:

- validate: ``problem.validate_detailed`` -> the named refusal and its phase, fed back verbatim, never charged;
- evaluate: ``problem.evaluate`` -> the objectives; ``CandidateInfeasibleError`` -> a refusal whose message (the
  toolchain's named reason with its remedy) is the feedback; ``problem.constraint_violation`` -> the graded violation
  and, when the problem has it, ``problem.violation_terms`` -> the shortfall per constraint;
- every evaluation writes one journal row: the design, the verdict, the objectives, the violation and its terms, the
  cost terms (``problem.meta``), the wall and the source of the candidate (the package's operator).

The budget counts distinct evaluations: the runner's ``materialize`` is the design's identity (its relevant loci), so
a repeat is served by the package's cache and never reaches the toolchain.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, cast

from mimarsinan.common.env import AGENT_EVOLVE_PYTHON_VAR, agent_evolve_python, agent_evolve_src
from mimarsinan.search.optimizers.agent_evolve_package.space import TypedSpace
from mimarsinan.search.optimizers.base import SearchOptimizer
from mimarsinan.search.problem import CandidateInfeasibleError, SearchProblem
from mimarsinan.search.results import Candidate, Goal, ObjectiveSpec, SearchResult, nondominated_front

ConfigT = Dict[str, Any]
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner.py")


class BridgeError(RuntimeError):
    """The package side stopped or answered out of protocol."""


@dataclass
class AgentEvolvePackageOptimizer(SearchOptimizer[ConfigT]):
    """Runs ``agent_evolve.optimize(problem, budget, seed, stack="v100")`` on the toolchain's problem.

    ``arm`` "agent_evolve" is the package in its default configuration (its default model unless ``model`` names
    one). Any other value names a comparison arm ``path.py:function`` that runs on the same bridged problem, so
    every arm sees the same space, the same evaluator and the same budget in distinct evaluations."""

    space: TypedSpace
    budget: int
    out_dir: str
    seed: int = 0
    python: Optional[str] = None
    package_src: Optional[str] = None
    model: Optional[str] = None
    dotenv: Optional[str] = None
    arm: str = "agent_evolve"
    v100_config: Optional[Mapping[str, Any]] = None
    journal_path: Optional[str] = None
    extra_env: Mapping[str, str] = field(default_factory=dict)
    verbose: bool = True

    def _command(self, spec_path: str, req_fd: int) -> List[str]:
        python = self.python or agent_evolve_python()
        if not python:
            raise BridgeError(f"no interpreter for the package: pass python= or set "
                              f"{AGENT_EVOLVE_PYTHON_VAR}")
        cmd = [python, RUNNER, "--spec", spec_path, "--out", self.out_dir, "--budget", str(int(self.budget)),
               "--seed", str(int(self.seed)), "--req-fd", str(req_fd), "--arm", self.arm]
        if self.model:
            cmd += ["--model", self.model]
        if self.v100_config is not None:
            cmd += ["--v100-config", json.dumps(dict(self.v100_config))]
        return cmd

    def _env(self) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        src = self.package_src or agent_evolve_src()
        if src:
            env["PYTHONPATH"] = src
        if self.dotenv:
            env["AGENTEVOLVE_DOTENV"] = self.dotenv  # the package loads a named file only
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(k, "1")
        env.update(self.extra_env)
        return env

    # ------------------------------------------------------------------ the toolchain's answers
    def _validate(self, problem: SearchProblem, config: ConfigT) -> Dict[str, Any]:
        detailed = problem.validate_detailed(config)
        if detailed.is_valid:
            return {"ok": True}
        return {"ok": False, "phase": detailed.failure_phase or "constraint",
                "message": detailed.error_message or "refused by the toolchain's validation"}

    def _evaluate(self, problem: SearchProblem, config: ConfigT) -> Dict[str, Any]:
        reply: Dict[str, Any]
        try:
            objectives = problem.evaluate(config)
            reply = {"ok": True, "objectives": {k: float(v) for k, v in objectives.items()}}
        except CandidateInfeasibleError as exc:
            reply = {"ok": False, "message": str(exc)}
        violation = float(problem.constraint_violation(config))
        reply["violation"] = max(0.0, violation)
        terms = getattr(problem, "violation_terms", None)
        if callable(terms):
            reply["violation_terms"] = {k: float(v) for k, v in cast(Mapping[str, float], terms(config) or {}).items()}
        return reply

    def _journal(self, row: Dict[str, Any]) -> None:
        if not self.journal_path:
            return
        with open(self.journal_path, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    # ------------------------------------------------------------------ the run
    def optimize(self, problem: SearchProblem[ConfigT], reporter=None) -> SearchResult[ConfigT]:
        os.makedirs(self.out_dir, exist_ok=True)
        spec_path = os.path.join(self.out_dir, "spec.json")
        with open(spec_path, "w") as fh:
            json.dump(self.space.to_spec(), fh, indent=1, default=str)
        read_fd, write_fd = os.pipe()
        log = open(os.path.join(self.out_dir, "runner.log"), "a")
        proc = subprocess.Popen(self._command(spec_path, write_fd), stdin=subprocess.PIPE, stdout=log,
                                stderr=subprocess.STDOUT, env=self._env(), pass_fds=(write_fd,), text=True)
        os.close(write_fd)
        assert proc.stdin is not None, "stdin=PIPE gives the runner a pipe"
        requests = os.fdopen(read_fd, "r")
        rows: List[Candidate[ConfigT]] = []
        history: List[Dict[str, Any]] = []
        charged = 0
        result_path: Optional[str] = None
        started = time.time()
        try:
            for line in requests:
                msg = json.loads(line)
                op = msg.get("op")
                if op == "done":
                    result_path = msg.get("result")
                    break
                config = dict(msg.get("identity") or {})
                full = {**dict(self.space.fixed), **config}
                if op == "validate":
                    reply = self._validate(problem, full)
                elif op == "evaluate":
                    t0 = time.time()
                    reply = self._evaluate(problem, full)
                    wall = time.time() - t0
                    charged += 1
                    meta = problem.meta(full) or {}
                    row = {"n": charged, "arm": self.arm, "seed": self.seed, "source": msg.get("origin"),
                           "design": config, "verdict": "ok" if reply["ok"] else "refused",
                           "message": reply.get("message"), "objectives": reply.get("objectives"),
                           "violation": reply.get("violation"), "violation_terms": reply.get("violation_terms"),
                           "cost_terms": meta, "wall_s": wall, "t": time.time() - started}
                    self._journal(row)
                    history.append(row)
                    if reply["ok"]:
                        rows.append(Candidate(configuration=full, objectives=dict(reply["objectives"]),
                                              metadata={"violation": reply.get("violation"), "n": charged}))
                    if self.verbose:
                        print(f"[agent_evolve_package] {charged}/{self.budget} {row['verdict']} "
                              f"{row['source']} {json.dumps(row['objectives'])}", flush=True)
                else:
                    raise BridgeError(f"unknown request {op!r}")
                proc.stdin.write(json.dumps({"id": msg.get("id"), **reply}, default=str) + "\n")
                proc.stdin.flush()
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            code = proc.wait()
            log.close()
        if result_path is None:
            raise BridgeError(f"the package side ended (exit {code}) before it reported a result; see "
                              f"{os.path.join(self.out_dir, 'runner.log')}")
        summary = json.load(open(result_path))
        objectives = [ObjectiveSpec(o.name, cast(Goal, o.goal)) for o in self.space.objectives]
        feasible = [c for c in rows if not c.metadata.get("violation")]
        front = [feasible[i] for i in nondominated_front([c.objectives for c in feasible], objectives)]
        best = front[0] if front else (rows[0] if rows else Candidate(configuration={}, objectives={}))
        history.append({"summary": summary})
        return SearchResult(objectives=objectives, best=best, pareto_front=front, all_candidates=rows,
                            history=history)
