"""The catalogue's agent_evolve names: the package backend, the legacy loop, and the keys a run declares."""

from __future__ import annotations

import pytest

from mimarsinan.pipelining.pipeline_steps.config.architecture_search_helpers import (
    OPTIMIZER_BUILDERS, create_optimizer)
from mimarsinan.search.optimizers.agent_evolve_package.toolchain_optimizer import ToolchainAgentEvolveOptimizer
from mimarsinan.search.optimizers.catalog import OPTIMIZER_IDS, optimizer_options


def _create(name, arch_cfg, **kw):
    return create_optimizer(optimizer_type=name, arch_cfg=arch_cfg, search_mode="hardware", arch_options=[], seed=5,
                            pop_size=4, generations=2, target_tq=4, **kw)


class TestTheCatalogueRoundTrip:
    def test_both_names_are_catalogued_and_built(self):
        assert {"agent_evolve", "agent_evolve_legacy"} <= set(OPTIMIZER_IDS) == set(OPTIMIZER_BUILDERS)
        assert {o["id"] for o in optimizer_options()} == set(OPTIMIZER_IDS)

    def test_agent_evolve_builds_the_package_backend_from_the_declared_keys(self, tmp_path):
        opt = _create("agent_evolve", {
            "evaluation_budget": 30, "agent_model": "openrouter:some/model", "agent_evolve_python": "/x/python",
            "agent_evolve_src": "/x/src", "dotenv": "/x/.env", "v100_config": {"agent": False},
            "option_axes": ["encoding_layer_placement"]}, weight_bits=5, working_directory=str(tmp_path))
        assert isinstance(opt, ToolchainAgentEvolveOptimizer)
        assert (opt.budget, opt.seed, opt.model, opt.python, opt.package_src, opt.dotenv) == (
            30, 5, "openrouter:some/model", "/x/python", "/x/src", "/x/.env")
        assert opt.v100_config == {"agent": False}
        assert opt.out_dir == str(tmp_path / "agent_evolve")
        assert [a.key for a in opt.option_axes] == ["encoding_layer_placement"]
        assert opt.description.weight_bits == 5, "the run's weight width reaches the description"

    def test_absent_keys_take_the_packages_defaults(self):
        opt = _create("agent_evolve", {"evaluation_budget": 6})
        assert (opt.model, opt.python, opt.package_src, opt.dotenv, opt.v100_config, opt.out_dir) == (
            None, None, None, None, None, None)

    def test_agent_evolve_without_a_budget_is_refused_by_name(self):
        with pytest.raises(ValueError, match="evaluation_budget.*agent_evolve_legacy"):
            _create("agent_evolve", {})

    def test_agent_evolve_legacy_builds_the_in_house_loop(self):
        from mimarsinan.search.optimizers.agent_evolve import AgentEvolveOptimizer

        opt = _create("agent_evolve_legacy", {"agent_model": "openai:gpt-4o"}, weight_bits=5)
        assert isinstance(opt, AgentEvolveOptimizer)
        assert "5 (fixed)" in str(opt.config_schema)

    def test_a_backend_without_a_working_directory_refuses_to_run(self):
        opt = _create("agent_evolve", {"evaluation_budget": 6})
        with pytest.raises(ValueError, match="working directory"):
            opt.optimize(object())
