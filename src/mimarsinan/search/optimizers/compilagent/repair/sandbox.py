"""Run one repair candidate in its own process, with a wall limit, a CPU-time limit and an address-space limit.

The parent never imports candidate code. It writes the candidate to its own file, starts the checker process
(``repair.worker``), and reads back the verdict. It then compares the reference fingerprint the process reports with
the target's trusted one (taken by a run of the unmodified model, before any candidate existed), so a verdict computed
against another reference is refused.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

WORKER = "mimarsinan.certification.repair.worker"


@dataclass(frozen=True)
class SandboxLimits:
    wall_s: int = 1200
    cpu_s: int = 2400
    address_space_gib: Optional[int] = None  # None: the enclosing scope's memory cap is the limit


def _limiter(limits: SandboxLimits):
    def apply() -> None:
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_s, limits.cpu_s + 30))
        if limits.address_space_gib:
            cap = int(limits.address_space_gib) * 1024 ** 3
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    return apply


def run_candidate(
    target_json: Path,
    candidate_source: Optional[str],
    workdir: Path,
    *,
    tag: str,
    limits: SandboxLimits = SandboxLimits(),
    host_share_cap: float = 0.55,
    chip_json: Optional[Path] = None,
    trusted_digest: Optional[Dict[str, Optional[str]]] = None,
    python: str = sys.executable,
) -> Dict[str, Any]:
    """The verdict of one candidate (``None``: the unmodified model) as the checker process reports it."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"{tag}.verdict.json"
    log = workdir / f"{tag}.log"
    args = [python, "-B", "-m", WORKER, "--target", str(target_json), "--out", str(out),
            "--host-share-cap", str(host_share_cap)]
    if candidate_source is not None:
        path = workdir / f"{tag}.py"
        path.write_text(candidate_source)
        args += ["--candidate", str(path)]
    if chip_json is not None:
        args += ["--chip", str(chip_json)]
    started = time.time()
    status: Dict[str, Any] = {}
    with open(log, "w") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, preexec_fn=_limiter(limits),
                                cwd=str(workdir))
        try:
            proc.wait(timeout=limits.wall_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.wait()
            status["timeout"] = True
    status["returncode"] = proc.returncode
    status["wall_s"] = round(time.time() - started, 2)
    if out.exists():
        verdict = json.loads(out.read_text())
    else:
        tail = log.read_text()[-1500:] if log.exists() else ""
        reason = (f"the check exceeded its wall limit of {limits.wall_s} s" if status.get("timeout") else
                  f"the check process ended with code {proc.returncode} (killed by a memory or CPU limit, or a "
                  "crash) before writing a verdict")
        verdict = {"ok": False, "gates": [{"gate": "check process", "ok": False, "words": reason}],
                   "log_tail": tail}
    verdict["process"] = status
    if trusted_digest is not None and verdict.get("reference_outputs_digest") is not None:
        same = (verdict.get("reference_outputs_digest") == trusted_digest.get("reference_outputs_digest")
                and verdict.get("reference_state_digest") == trusted_digest.get("reference_state_digest"))
        verdict["reference_matches_trusted"] = same
        if not same:
            verdict["ok"] = False
            verdict.setdefault("gates", []).append({"gate": "trusted reference", "ok": False,
                                                    "words": "the reference fingerprint differs from the trusted one"})
    return verdict


def verdict_words(verdict: Dict[str, Any], limit: int = 2400) -> str:
    """The verdict as the agent reads it: every gate up to the first that failed, each in words."""
    lines = []
    for gate in verdict.get("gates", []):
        mark = "PASS" if gate.get("ok") else "FAIL"
        lines.append(f"[{mark}] {gate.get('gate')}: {gate.get('words')}")
        sites = gate.get("sites") or []
        if not gate.get("ok") and sites:
            lines.append("    where: " + " <- ".join(reversed(sites)))
    if verdict.get("checker_error"):
        lines.append(f"[FAIL] checker: {verdict['checker_error']}")
    if verdict.get("ok"):
        lines.append("ALL GATES PASS: the repair is verified.")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 20] + "\n... (truncated)"


__all__ = ["SandboxLimits", "run_candidate", "verdict_words"]
