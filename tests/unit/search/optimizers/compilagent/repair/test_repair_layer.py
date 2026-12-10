"""The repair layer: lint, modes and harness block, codec, backend bookkeeping, verdict words, path sanitizing."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from mimarsinan.search.optimizers.compilagent.repair import llm as repair_llm
from mimarsinan.search.optimizers.compilagent.repair.codec import REPAIR_CODEC, extract_code
from mimarsinan.certification.repair.lint import lint_candidate
from mimarsinan.search.optimizers.compilagent.repair.modes import HarnessConfig, get_mode, modes
from mimarsinan.search.optimizers.compilagent.repair.sandbox import verdict_words

TIMM_REASON = "timm is not installed: the repair layer builds timm targets (an undeclared dependency)"

GOOD = '''
import torch
import torch.nn as nn


class Wrap(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]


def rewrite(model):
    for name, child in list(model.named_children()):
        setattr(model, name, child)
    return Wrap(model)
'''


def test_lint_accepts_a_plain_rewrite():
    assert lint_candidate(GOOD).ok


@pytest.mark.parametrize("snippet, rule", [
    ("import os\ndef rewrite(model):\n    return model\n", "import outside the allowed packages"),
    ("import mimarsinan\ndef rewrite(model):\n    return model\n", "import outside the allowed packages"),
    ("def rewrite(model):\n    return eval('model')\n", "forbidden built-in"),
    ("def rewrite(model):\n    return rewrite.__globals__\n", "dunder attribute"),
    ("def rewrite(model):\n    return model.__class__.__bases__\n", "dunder attribute"),
    ("import torch\ndef rewrite(model):\n    torch.cat = None\n    return model\n", "assignment into an imported module"),
    ("import torch\ndef rewrite(model):\n    setattr(torch.nn.functional, 'relu', None)\n    return model\n",
     "setattr on an imported module"),
    ("import torch\ndef rewrite(model):\n    torch.set_default_dtype(torch.float32)\n    return model\n",
     "call that changes global torch state"),
    ("import torch\ndef rewrite(model):\n    return torch._C\n", "private attribute of a library"),
    ("def other(model):\n    return model\n", "missing entry point"),
    ("def rewrite(model:\n", "syntax error"),
])
def test_lint_refuses_by_name(snippet, rule):
    report = lint_candidate(snippet)
    assert not report.ok
    assert any(f.rule == rule for f in report.findings), report.words()


def test_harness_block_selects_only_validated_archetypes():
    block = HarnessConfig.from_config({"archetype": "cascade", "evaluations": 8, "extra": {"cascade": {}}})
    assert block.request_extra(3)["max_candidates"] == 8 and block.request_extra(3)["seed"] == 3
    with pytest.raises(ValueError, match="validated"):
        HarnessConfig.from_config({"archetype": "pydantic_ai"})
    with pytest.raises(ValueError, match="unknown keys"):
        HarnessConfig.from_config({"archetype": "archetype_sr", "turns": 3})


def test_mode_registry():
    assert {"conversion_reach", "deployability"} <= set(modes())
    assert get_mode("deployability").needs_chip and "chip accepts" in get_mode("deployability").gates
    assert not get_mode("conversion_reach").needs_chip
    with pytest.raises(KeyError):
        get_mode("nope")


def test_codec_round_trip_and_prompts():
    text = "Here it is:\n```python\n" + GOOD.strip() + "\n```\n"
    code = extract_code(text)
    assert code is not None and "def rewrite" in code
    args = REPAIR_CODEC.propose_args(code, description="d")
    assert args["interventions"][0]["target_kind"] == "source_replace"
    prompt = REPAIR_CODEC.base_prompt({"task_description": "TASK", "reference_source": "SRC"})
    assert "TASK" in prompt and "SRC" in prompt and "def rewrite" in prompt
    assert REPAIR_CODEC.menu_dropout_prompt({"task_description": "T"}, rng=random.Random(0)).startswith(
        REPAIR_CODEC.base_prompt({"task_description": "T"})[:40])
    failed = REPAIR_CODEC.feedback_for_run_result({"successful": False, "compile_diagnostics": "[FAIL] traces: x"})
    assert "did NOT pass" in failed and "[FAIL] traces" in failed
    assert REPAIR_CODEC.incumbent_block(None, last_delta_pct=None)
    assert lint_candidate(REPAIR_CODEC.incumbent_seed({})).ok


def test_codec_registers_with_compilagent():
    from compilagent.integrations.archetype_harnesses.candidate_codec import codec_for_context, unregister_codec

    from mimarsinan.search.optimizers.compilagent.repair import codec

    codec.register()
    try:
        assert codec_for_context({"backend_id": codec.BACKEND_ID}).name == "repair"
    finally:
        unregister_codec(codec.BACKEND_ID)


def test_verdict_words_name_each_gate_and_the_site():
    words = verdict_words({"ok": False, "gates": [
        {"gate": "lint", "ok": True, "words": "the edit lint passes"},
        {"gate": "traces", "ok": False, "words": "the tracer stops", "sites": ["a.py:1 in f: x", "b.py:2 in g: y"]},
    ]})
    assert "[PASS] lint" in words and "[FAIL] traces" in words and "b.py:2" in words


def test_backend_counts_evaluations_and_stops_after_a_repair(tmp_path, monkeypatch):
    from compilagent import Intervention, Plan
    from compilagent.core.plan import Target

    from mimarsinan.search.optimizers.compilagent.repair import backend as backend_module

    calls = []

    def fake_run(target_json, source, workdir, **kwargs):
        calls.append(source)
        return {"ok": "PASS" in source, "gates": [{"gate": "g", "ok": "PASS" in source, "words": "w"}]}

    monkeypatch.setattr(backend_module, "run_candidate", fake_run)
    episode = backend_module.EpisodeTarget(target_json=tmp_path / "t.json", workdir=tmp_path, trusted_digest={},
                                           max_evaluations=2)
    backend = backend_module.MimarsinanSourceBackend(episode)

    def plan(source):
        return Plan(interventions=(Intervention(target=Target(kind="source_replace", selector="model_rewrite"),
                                                payload={"module_source": source}),))

    assert backend.compile(None, Plan(), artifact_dir=tmp_path).ok  # the baseline costs nothing
    assert not backend.compile(None, plan("def rewrite(m):\n    return m  # a\n"), artifact_dir=tmp_path).ok
    assert not backend.compile(None, plan("def rewrite(m):\n    return m  # a\n"), artifact_dir=tmp_path).ok
    assert len(calls) == 1  # a repeated module is not checked again
    assert backend.compile(None, plan("def rewrite(m):\n    return m  # PASS\n"), artifact_dir=tmp_path).ok
    stopped = backend.compile(None, plan("def rewrite(m):\n    return m  # PASS 2\n"), artifact_dir=tmp_path)
    assert not stopped.ok and "already holds a verified repair" in stopped.diagnostics
    assert len(calls) == 2 and [r["ok"] for r in backend.records] == [False, True]
    refused = backend.validate_intervention(Intervention(target=Target(kind="source_replace"),
                                                         payload={"module_source": "import os\n"}))
    assert not refused.ok and backend.lint_refusals


def test_sanitize_strips_paths():
    text = "File /home/someone/scratch/x/cand_01.py line 3; /home/someone/.venv/lib/site-packages/timm/models/vit.py:5"
    clean = repair_llm.sanitize(text)
    assert "/home/" not in clean and "someone" not in clean
    assert "cand_01.py" in clean and "timm/models/vit.py" in clean


def test_read_key_takes_the_environment_then_the_named_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    assert repair_llm.read_key(None) == "from-env"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    keys = tmp_path / "keys.env"
    keys.write_text("OTHER=1\nOPENROUTER_API_KEY='from-file'\n")
    assert repair_llm.read_key(keys) == "from-file"
    assert repair_llm.read_key(None) == ""


def test_ledger_sums_costs(tmp_path):
    ledger = repair_llm.Ledger(Path(tmp_path) / "l.jsonl", limit_usd=1.0, context={"run": "t"})
    ledger.append({"cost_usd": 0.25})
    ledger.append({"cost_usd": 0.5})
    assert ledger.spent() == pytest.approx(0.75)


def test_run_config_refuses_unknown_keys_and_a_plain_loop(tmp_path):
    pytest.importorskip("timm", reason=TIMM_REASON)
    from mimarsinan.search.optimizers.compilagent.repair.run import run_config

    with pytest.raises(ValueError, match="unknown keys"):
        run_config({"harness": {"archetype": "cascade"}, "targets": [], "turns": 3}, tmp_path)
    with pytest.raises(ValueError, match="validated"):
        run_config({"harness": {"archetype": "pydantic_ai"}, "targets": []}, tmp_path)
    with pytest.raises(ValueError, match="needs a chip"):
        run_config({"mode": "deployability", "harness": {"archetype": "cascade"}, "targets": []}, tmp_path)


def test_example_configuration_parses():
    import json

    from mimarsinan.search.optimizers.compilagent.repair.modes import HarnessConfig

    example = Path(__file__).resolve().parents[6] / "examples" / "repair_conversion_reach_compilagent.json"
    config = json.loads(example.read_text())
    assert HarnessConfig.from_config(config["harness"]).archetype == "cascade"


def test_the_deployability_mode_is_refused_as_not_implemented_before_any_model_call(tmp_path, monkeypatch):
    pytest.importorskip("timm", reason=TIMM_REASON)
    from mimarsinan.certification.repair.chip_gate import ChipGateNotImplementedError
    import mimarsinan.search.optimizers.compilagent.repair.run as repair_run
    from mimarsinan.search.optimizers.compilagent.repair.modes import chip_for

    assert issubclass(ChipGateNotImplementedError, NotImplementedError)
    with pytest.raises(ChipGateNotImplementedError, match="not implemented"):
        chip_for(get_mode("deployability"), {"cores": []})
    with pytest.raises(ValueError, match="needs a chip"):
        chip_for(get_mode("deployability"), None)
    assert chip_for(get_mode("conversion_reach"), {"cores": []}) is None

    def no_key(*_args, **_kwargs):
        raise AssertionError("the model key is read only after the mode is admitted")

    monkeypatch.setattr(repair_run, "read_key", no_key)
    with pytest.raises(ChipGateNotImplementedError, match="not implemented"):
        repair_run.run_config({"mode": "deployability", "harness": {"archetype": "cascade"}, "chip": "chip.json",
                               "targets": []}, tmp_path)


def test_an_episode_with_a_chip_is_refused_before_the_model_is_built(tmp_path, monkeypatch):
    pytest.importorskip("timm", reason=TIMM_REASON)
    from mimarsinan.certification.repair.chip_gate import ChipGateNotImplementedError
    import mimarsinan.search.optimizers.compilagent.repair.episode as episode

    def no_build(*_args, **_kwargs):
        raise AssertionError("the model is built only after the mode is admitted")

    monkeypatch.setattr(episode, "build_model", no_build)
    with pytest.raises(ChipGateNotImplementedError, match="not implemented"):
        episode.run_episode(target=None, target_json=tmp_path / "target.json", baseline={},
                            mode=get_mode("deployability"), harness=HarnessConfig(archetype="cascade"), seed=0,
                            workdir=tmp_path / "episode", ledger=None, key="", chip_json=tmp_path / "chip.json")
