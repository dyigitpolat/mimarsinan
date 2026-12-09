"""Repair run from a configuration: one episode per target, the harness block choosing compilagent's archetype.

Configuration (JSON)::

    {
      "mode": "conversion_reach",                  # a registered repair mode (modes.modes())
      "harness": {"archetype": "cascade", "evaluations": 8,
                  "model": "openrouter:mistralai/mistral-large-2512", "extra": {}},
      "seed": 0,
      "targets": [{"target": "targets/vit.json", "baseline": "baseline/vit.verdict.json"}],
      "chip": null,                                # a chip description file for the deployability mode
      "ledger": "ledger.jsonl", "limit_usd": 10.0, "outdir": "episodes"
    }

``baseline`` is the checker's verdict on the unmodified target (``certification.repair.worker`` without a candidate):
its fingerprints are the trusted reference every candidate's verdict is compared with, and its stop is the task.
The model key is read from ``OPENROUTER_API_KEY`` or from the file ``key_file`` names; it is never written.

usage: python -m mimarsinan.search.optimizers.compilagent.repair.run CONFIG.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from mimarsinan.certification.repair.targets import RepairTarget
from mimarsinan.search.optimizers.compilagent.repair.episode import run_episode
from mimarsinan.search.optimizers.compilagent.repair.llm import Ledger, read_key
from mimarsinan.search.optimizers.compilagent.repair.modes import HarnessConfig, get_mode

KNOWN = {"mode", "harness", "seed", "targets", "chip", "chip_words", "ledger", "limit_usd", "outdir", "key_file"}


def run_config(config: Mapping[str, Any], base: Path) -> List[Dict[str, Any]]:
    unknown = sorted(set(config) - KNOWN)
    if unknown:
        raise ValueError(f"unknown keys in the repair configuration: {unknown}")
    mode = get_mode(str(config.get("mode", "conversion_reach")))
    harness = HarnessConfig.from_config(config["harness"])
    chip: Optional[Path] = (base / config["chip"]) if config.get("chip") else None
    if mode.needs_chip and chip is None:
        raise ValueError(f"repair mode {mode.name!r} needs a chip description")
    ledger = Ledger(base / config.get("ledger", "ledger.jsonl"), limit_usd=float(config.get("limit_usd", 10.0)),
                    context={"run": "repair", "mode": mode.name, "archetype": harness.archetype})
    key = read_key(Path(config["key_file"]) if config.get("key_file") else None)
    outdir = base / config.get("outdir", "episodes")
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in config["targets"]:
        target_json = base / entry["target"]
        target = RepairTarget.from_json(json.loads(target_json.read_text()))
        baseline = json.loads((base / entry["baseline"]).read_text())
        seed = int(config.get("seed", 0))
        record = run_episode(target=target, target_json=target_json, baseline=baseline, mode=mode, harness=harness,
                             seed=seed, workdir=outdir / f"{target.id}.{harness.archetype}.s{seed}", ledger=ledger,
                             key=key, chip_json=chip, chip_words=config.get("chip_words"))
        (outdir / f"{target.id}.{harness.archetype}.s{seed}.json").write_text(json.dumps(record, indent=1,
                                                                                         default=str))
        records.append(record)
    return records


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0])
    records = run_config(json.loads(path.read_text()), path.parent)
    for r in records:
        print(f"{r['target']}: repaired={r['repaired']} evaluations={r['evaluations']} cost=${r['cost_usd']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
