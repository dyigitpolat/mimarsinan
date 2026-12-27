"""One repair episode: a compilagent session over the ``mimarsinan_source`` backend, driven by an archetype harness.

The episode reads the target's baseline verdict (the unmodified model, checked by the same checker before any
candidate existed: its stop in words and the trusted reference fingerprint), writes the task in words, runs the
harness with the episode's evaluation budget E and stops at the first candidate that passes every gate. The record
holds every candidate with its verdict, every lint refusal, every model call with tokens and cost from the provider's
answer, and the winner's source with its digest.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from compilagent import (
    BenchmarkBudget,
    DtypePolicy,
    HarnessRunRequest,
    OptimizationSession,
    OptimizationWorkspace,
    ShapePolicy,
    ToleranceConfig,
    WorkloadInstance,
    WorkloadKind,
    WorkloadSpec,
    harness_registry,
    register_workload_safely,
    run_session,
)

import compilagent
import compilagent.integrations.archetype_harnesses  # noqa: F401  # pyright: ignore[reportUnusedImport] — registers the archetype harnesses

from mimarsinan.common.best_effort import best_effort
from mimarsinan.search.optimizers.compilagent.repair import codec as repair_codec
from mimarsinan.torch_mapping.conversion_probe import guarded
from mimarsinan.search.optimizers.compilagent.repair.backend import EpisodeTarget, MimarsinanSourceBackend
from mimarsinan.search.optimizers.compilagent.repair.codec import BACKEND_ID, VERIFICATION
from mimarsinan.search.optimizers.compilagent.repair.context import instance_attributes, module_tree, source_excerpts, stop_summary
from mimarsinan.search.optimizers.compilagent.repair.llm import Ledger, OpenRouterChat
from mimarsinan.search.optimizers.compilagent.repair.modes import HarnessConfig, RepairMode, chip_for
from mimarsinan.search.optimizers.compilagent.repair.sandbox import SandboxLimits
from mimarsinan.certification.repair.targets import RepairTarget, build_model

SYSTEM = ("You are an expert PyTorch engineer. You rewrite model code into an equivalent form that a deployment "
          "toolchain can trace and convert. You never change what the model computes.")


def task_text(target: RepairTarget, baseline: Dict[str, Any], tree: str, mode: RepairMode,
              chip_words: Optional[str] = None, instances: str = "") -> str:
    shape = ", ".join(str(v) for v in target.input_shape)
    lines = [
        f"Target model: {target.builder_call}, at random weights, eval mode. Input shape (batch, {shape}).",
        f"Repair mode: {mode.description}.",
        "Where the unmodified model stops in the toolchain (the toolchain's own words):",
        stop_summary(baseline),
    ]
    if chip_words:
        lines.append(chip_words)
    if instances:
        lines += ["The instances at the stop (read these attributes, do not guess others):", instances]
    lines += ["The model's submodules (name: class), to two levels:", tree,
              VERIFICATION.format(cap=mode.host_share_cap)]
    return "\n".join(lines)


def _git_head(path: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_episode(
    *,
    target: RepairTarget,
    target_json: Path,
    baseline: Dict[str, Any],
    mode: RepairMode,
    harness: HarnessConfig,
    seed: int,
    workdir: Path,
    ledger: Ledger,
    key: str,
    chip_json: Optional[Path] = None,
    chip_words: Optional[str] = None,
    limits: SandboxLimits = SandboxLimits(),
) -> Dict[str, Any]:
    chip_json = chip_for(mode, chip_json)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    repair_codec.register()
    model = build_model(target)
    excerpts = source_excerpts(model, baseline)
    tree = module_tree(model)
    instances = instance_attributes(model, baseline)
    del model
    reference_source = "\n\n".join(f"# --- {title}\n{text}" for title, text in excerpts)
    description = task_text(target, baseline, tree, mode, chip_words, instances)
    workload_id = f"repair_{target.id}_{uuid.uuid4().hex[:8]}"
    spec = WorkloadSpec(
        id=workload_id, title=f"repair {target.id}", description=description, kind=WorkloadKind.FULL_MODEL,
        backend_id=BACKEND_ID, dtype_policy=DtypePolicy(activation_dtype="fp64", param_dtype="fp64"),
        shape_policy=ShapePolicy(), tolerance=ToleranceConfig(atol=0.0, rtol=0.0, notes="decided by the gates"),
        budget=BenchmarkBudget(warmup=0, repetitions=1, max_seconds=1.0),
        metadata={"target_id": target.id, "reference_module_source": reference_source, "banned_patterns": []},
    )
    register_workload_safely(spec)(lambda s: WorkloadInstance(spec=s, forward=lambda: None))
    episode = EpisodeTarget(
        target_json=Path(target_json), workdir=workdir / "candidates",
        trusted_digest={k: baseline.get(k) for k in ("reference_state_digest", "reference_outputs_digest")},
        max_evaluations=int(harness.evaluations), host_share_cap=mode.host_share_cap, chip_json=chip_json,
        limits=limits,
    )
    backend = MimarsinanSourceBackend(episode)
    chat = OpenRouterChat(model=harness.model, ledger=ledger, key=key, max_tokens=harness.max_tokens)
    record: Dict[str, Any] = {
        "schema": "repair.episode/1", "target": target.id, "mode": mode.name, "harness": harness.serialize(),
        "seed": seed, "workdir": str(workdir), "task_description": description,
        "reference_source_titles": [t for t, _ in excerpts],
        "toolchain_commit": _git_head(Path(__file__).resolve().parents[5]),
        "compilagent_commit": _git_head(Path(compilagent.__file__).resolve().parents[2]),
    }
    def drive() -> Any:
        session = OptimizationSession(workload_id=workload_id, run_id=f"run-{uuid.uuid4().hex[:10]}",
                                      workspace=OptimizationWorkspace(session_cwd=workdir / "session"),
                                      backend=backend, max_candidates=1)
        agent = harness_registry.get(harness.archetype)
        setattr(agent, "_generate_override", chat.generate)  # the archetypes' generation seam
        request = HarnessRunRequest(toolset=session.toolset, system_instructions=SYSTEM,
                                    user_prompt="Repair the model.", model_id=harness.model,
                                    max_turns=int(harness.evaluations), max_tokens=int(harness.max_tokens),
                                    extra=harness.request_extra(seed))
        result = asyncio.run(run_session(session=session, harness=agent, request=request, max_continuations=0))
        with best_effort("finalize the repair session"):
            session.finalize()
        return result

    result, failure = guarded(drive)  # a failure of the episode is recorded, never hidden
    error = None if failure is None else f"{type(failure).__name__}: {failure}"
    if failure is not None:
        record["traceback"] = "".join(traceback.format_exception(type(failure), failure,
                                                                 failure.__traceback__))[-4000:]
    else:
        record["harness_result"] = {"final_text": getattr(result, "final_text", None),
                                    "metadata": getattr(result, "metadata", {})}
    winners = [r for r in backend.records if r["ok"]]
    record.update({
        "error": error,
        "repaired": bool(winners),
        "evaluations": len(backend.records),
        "first_success_index": winners[0]["index"] if winners else None,
        "winner_source": winners[0]["source"] if winners else None,
        "winner_digest": winners[0]["digest"] if winners else None,
        "candidates": backend.records,
        "lint_refusals": backend.lint_refusals,
        "llm_calls": chat.calls,
        "tokens_in": sum(c["tokens_in"] for c in chat.calls),
        "tokens_out": sum(c["tokens_out"] for c in chat.calls),
        "cost_usd": round(sum(c["cost_usd"] for c in chat.calls), 6),
        "wall_s": round(time.time() - started, 2),
        "check_wall_s": round(sum(r["wall_s"] for r in backend.records), 2),
    })
    return record


def episode_digest(record: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()[:16]


__all__ = ["SYSTEM", "run_episode", "task_text"]
