"""The toolchain's ``agent_evolve`` backend: AgentEvolve 1.0 over the run's search space as typed ladders.

At ``optimize`` the backend reads what only the problem knows (its objectives, its fixed model config, its declared
platform) and builds the ladders, their cards, the run's fixed values and the declared-platform seed; then it runs the
package through :class:`AgentEvolvePackageOptimizer` on the problem seen through the ladder codec, and hands back
the result in the joint problem's structured form, so the step deploys the winner exactly as it deploys NSGA-II's.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, Mapping, Optional, Sequence, cast

from mimarsinan.search.optimizers.agent_evolve_package.ladder_codec import (
    LadderCodec, LadderProblem, declared_platform_seed)
from mimarsinan.search.optimizers.agent_evolve_package.optimizer import AgentEvolvePackageOptimizer
from mimarsinan.search.optimizers.agent_evolve_package.toolchain_space import (
    run_fixed_values, typed_space_from_description)
from mimarsinan.search.optimizers.base import SearchOptimizer
from mimarsinan.search.optimizers.budget import EvaluationBudget, problem_budget, seal_ledger
from mimarsinan.search.option_axes import build_option_axes
from mimarsinan.search.results import Candidate, SearchResult
from mimarsinan.search.search_space_description import SearchSpaceDescription

ConfigT = Dict[str, Any]


@dataclass
class ToolchainAgentEvolveOptimizer(SearchOptimizer[ConfigT]):
    """``agent_evolve.optimize(problem, budget, seed, stack="v100")`` on the run's joint problem.

    ``budget`` counts distinct evaluations. ``out_dir`` holds the spec, the package's card, its log, its result and
    the journal (one row per evaluation). ``model`` None = the package's default model; ``v100_config`` None = the
    package's default configuration (tests and ablations name one)."""

    description: SearchSpaceDescription
    budget: int
    out_dir: Optional[str]
    seed: int = 0
    option_axes: Sequence[Any] = ()
    model: Optional[str] = None
    python: Optional[str] = None
    package_src: Optional[str] = None
    dotenv: Optional[str] = None
    v100_config: Optional[Mapping[str, Any]] = None
    model_type: str = ""
    verbose: bool = True

    def bridge(self, problem: Any) -> "tuple[AgentEvolvePackageOptimizer, LadderProblem]":
        """The package run this backend makes on ``problem``, and the problem it answers through."""
        if not self.out_dir:
            raise ValueError("the agent_evolve backend writes its spec, card and journal under the run's working "
                             "directory, and none was given")
        codec = LadderCodec.from_description(self.description, self.option_axes)
        ladder_problem = LadderProblem(problem, codec)
        searched = [lo.key for lo in codec.loci if lo.kind == "option"]
        fixed = run_fixed_values(self.description, fixed_model_config=getattr(problem, "fixed_model_config", None),
                                 searched=searched)
        seed = declared_platform_seed(codec, problem)
        space = typed_space_from_description(
            self.description, [o.name for o in problem.objectives], fixed, option_axes=self.option_axes,
            seeds=[seed] if seed else [], model_type=self.model_type)
        package = AgentEvolvePackageOptimizer(
            space=space, budget=int(self.budget), out_dir=str(self.out_dir), seed=int(self.seed), python=self.python,
            package_src=self.package_src, model=self.model, dotenv=self.dotenv, v100_config=self.v100_config,
            journal_path=os.path.join(str(self.out_dir), "journal.jsonl"), verbose=self.verbose)
        return package, ladder_problem

    def optimize(self, problem: Any, reporter=None) -> SearchResult[ConfigT]:
        package, ladder_problem = self.bridge(problem)
        started = perf_counter()
        flat = package.optimize(cast(Any, ladder_problem), reporter=reporter)  # the problem asked about ladder points
        wall_s = perf_counter() - started
        structured: Dict[int, Candidate[ConfigT]] = {}

        def lift(c: Candidate) -> Candidate[ConfigT]:
            if id(c) not in structured:
                point = package.space.identity(c.configuration) if c.configuration else {}
                structured[id(c)] = Candidate(
                    configuration=ladder_problem.structured(c.configuration) if c.configuration else {},
                    objectives=dict(c.objectives), metadata={**dict(c.metadata or {}), "ladder_point": point})
            return structured[id(c)]

        budget = problem_budget(problem)
        return SearchResult(
            objectives=flat.objectives, best=lift(flat.best), pareto_front=[lift(c) for c in flat.pareto_front],
            all_candidates=[lift(c) for c in flat.all_candidates], history=flat.history,
            ledger=seal_ledger(budget, wall_s=wall_s, stopped_at_boundary=bool(budget is not None and budget.exhausted)))


def from_request(request: Any, budget: Optional[EvaluationBudget]) -> ToolchainAgentEvolveOptimizer:
    """The catalogue's ``agent_evolve`` backend, built from a run's ``OptimizerRequest`` and its declared budget.

    Declared in ``arch_search``: ``evaluation_budget`` (distinct evaluations, required), ``seed``, ``agent_model``
    (absent = the package's default model), ``agent_evolve_python`` (the package environment's interpreter, else env
    AGENT_EVOLVE_PYTHON), ``agent_evolve_src`` (else env AGENT_EVOLVE_SRC), ``dotenv`` (a .env file the package
    loads, absent = none), ``v100_config`` (the package's configuration, absent = its default) and ``option_axes``.
    The spec, card, log, result and journal go to ``<working directory>/agent_evolve``.
    """
    if budget is None or budget.limit is None:
        raise ValueError("arch_search.optimizer 'agent_evolve' spends a declared number of distinct evaluations: "
                         "declare arch_search.evaluation_budget (or name agent_evolve_legacy for the in-house loop)")
    declared = request.arch_cfg.get
    return ToolchainAgentEvolveOptimizer(
        description=request.description, budget=int(budget.limit), seed=int(request.seed),
        out_dir=(os.path.join(str(request.working_directory), "agent_evolve") if request.working_directory else None),
        option_axes=build_option_axes(declared("option_axes")), model=declared("agent_model") or None,
        python=declared("agent_evolve_python") or None, package_src=declared("agent_evolve_src") or None,
        dotenv=declared("dotenv") or None, v100_config=declared("v100_config"))


__all__ = ["ToolchainAgentEvolveOptimizer", "from_request"]
