"""``mimarsinan_source``: a compilagent backend whose candidate is a model-rewrite module, checked by the toolchain.

A candidate is one ``source_replace`` intervention carrying a Python module. ``validate_intervention`` runs the edit
lint (a refused module spends no evaluation). ``compile`` runs the module in its own checker process with limits
(``sandbox.run_candidate``) and reports every gate in words: a candidate compiles only when it passes every gate the
repair mode names, so the session counts a validated candidate exactly when the toolchain verified the repair. The
evaluation cap of the episode is enforced here, for every harness alike. Every candidate and verdict is recorded.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from compilagent import (
    Analysis,
    BackendBase,
    CompileResult,
    CorrectnessResult,
    DeviceCapability,
    Intervention,
    Plan,
    SearchSpace,
    TimingResult,
    ToleranceConfig,
    ValidationResult,
    WorkloadSpec,
)
from compilagent.core.search_space import DerivationEvidence, Lever, StructuredJsonRange

from mimarsinan.search.optimizers.compilagent.repair.codec import BACKEND_ID
from mimarsinan.certification.repair.lint import lint_candidate
from mimarsinan.search.optimizers.compilagent.repair.sandbox import SandboxLimits, run_candidate, verdict_words

SELECTOR = "model_rewrite"


@dataclass
class EpisodeTarget:
    """What one episode repairs and how a candidate is checked."""

    target_json: Path
    workdir: Path
    trusted_digest: Dict[str, str]
    max_evaluations: int = 8
    host_share_cap: float = 0.55
    chip_json: Optional[Path] = None
    limits: SandboxLimits = field(default_factory=SandboxLimits)
    python: Optional[str] = None


class MimarsinanSourceBackend(BackendBase):
    id = BACKEND_ID
    artifact_stages = ()

    def __init__(self, episode: EpisodeTarget, extra_tools: Sequence[Any] = ()) -> None:
        self.episode = episode
        self.records: List[Dict[str, Any]] = []
        self.lint_refusals: List[Dict[str, Any]] = []
        self._verdicts: Dict[str, Dict[str, Any]] = {}
        self._extra_tools = tuple(extra_tools)

    # ---- description

    def device_capability(self) -> DeviceCapability:
        return DeviceCapability(arch="cpu", capability_int=None, name="mimarsinan conversion and mapping checks",
                                memory_total_bytes=None, memory_peak_bandwidth_gbps=None)

    def analyze(self, workload: WorkloadSpec, *, baseline_artifacts: Sequence[Path]) -> Analysis:
        return Analysis(summary={"kind": workload.kind.value, "target": workload.metadata.get("target_id")})

    def derive_search_space(self, workload: WorkloadSpec, analysis: Analysis) -> SearchSpace:
        lever = Lever(
            id="model_rewrite", target_kind="source_replace", target_selector=SELECTOR,
            range=StructuredJsonRange(examples=({"module_source": "def rewrite(model):\n    return model\n"},),
                                      schema_hint="a Python module defining rewrite(model) -> nn.Module"),
            default=None, description="a Python module defining rewrite(model) -> nn.Module",
            evidence=DerivationEvidence(rule="one free-form source lever", signal="repair mode"),
            backend_id=self.id,
        )
        return SearchSpace(workload_id=workload.id, backend_id=self.id, levers=(lever,))

    def validate_intervention(self, intervention: Intervention) -> ValidationResult:
        if intervention.target.kind != "source_replace":
            return ValidationResult(ok=False, errors=(f"unknown target kind {intervention.target.kind!r}; the only "
                                                      "lever is source_replace",))
        payload = intervention.payload if isinstance(intervention.payload, Mapping) else {}
        source = payload.get("module_source")
        if not isinstance(source, str) or not source.strip():
            return ValidationResult(ok=False, errors=("payload.module_source must hold the module's source",))
        report = lint_candidate(source)
        if not report.ok:
            self.lint_refusals.append({"time": time.time(), "digest": _digest(source), "source": source,
                                       "words": report.words()})
            return ValidationResult(ok=False, errors=(report.words(),))
        return ValidationResult(ok=True)

    # ---- the check

    def compile(self, workload: WorkloadSpec, plan: Plan, *, artifact_dir: Path,
                pass_callback: Any = None) -> CompileResult:
        if not plan.interventions:
            return CompileResult(ok=True, elapsed_ms=0.0, diagnostics="the unmodified model (its stop is in the task)")
        source = plan.interventions[-1].payload["module_source"]
        key = _digest(source)
        if key in self._verdicts:
            verdict = self._verdicts[key]
            return self._result(verdict, repeated=True)
        if any(r["ok"] for r in self.records):
            return CompileResult(ok=False, elapsed_ms=0.0, diagnostics=(
                "the episode already holds a verified repair: no further candidate is checked"))
        evaluated = sum(1 for r in self.records if not r.get("repeated"))
        if evaluated >= self.episode.max_evaluations:
            return CompileResult(ok=False, elapsed_ms=0.0, diagnostics=(
                f"evaluation budget spent: {self.episode.max_evaluations} candidates were checked in this episode"))
        index = evaluated + 1
        started = time.time()
        verdict = run_candidate(
            self.episode.target_json, source, self.episode.workdir, tag=f"cand_{index:02d}",
            limits=self.episode.limits, host_share_cap=self.episode.host_share_cap,
            chip_json=self.episode.chip_json, trusted_digest=self.episode.trusted_digest,
            **({"python": self.episode.python} if self.episode.python else {}),
        )
        self._verdicts[key] = verdict
        self.records.append({"index": index, "time": started, "wall_s": round(time.time() - started, 2),
                             "digest": key, "source": source, "ok": bool(verdict.get("ok")),
                             "stage_reached": verdict.get("stage_reached"), "verdict": verdict})
        return self._result(verdict)

    def _result(self, verdict: Dict[str, Any], repeated: bool = False) -> CompileResult:
        words = verdict_words(verdict)
        if repeated:
            words = "(this exact module was checked before in this episode)\n" + words
        return CompileResult(ok=bool(verdict.get("ok")), elapsed_ms=float(verdict.get("wall_s") or 0.0) * 1000.0,
                             diagnostics=words, metadata={"stage_reached": verdict.get("stage_reached")})

    def time_workload(self, workload: WorkloadSpec, plan: Plan, *, warmup: int, repetitions: int,
                      max_seconds: Optional[float] = None) -> TimingResult:
        # A repair has no speed: one constant signal, so the session counts a verified candidate as validated.
        return TimingResult(timings_ms=(1.0,), median_ms=1.0, p20_ms=1.0, p80_ms=1.0)

    def validate_correctness(self, workload: WorkloadSpec, baseline: CompileResult, candidate: CompileResult,
                             tolerance: ToleranceConfig) -> CorrectnessResult:
        return CorrectnessResult(ok=bool(candidate.ok), diagnostics="every gate of the repair mode passed")

    def list_introspection_tools(self) -> Sequence[Any]:
        return self._extra_tools


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:16]


__all__ = ["EpisodeTarget", "MimarsinanSourceBackend", "SELECTOR"]
