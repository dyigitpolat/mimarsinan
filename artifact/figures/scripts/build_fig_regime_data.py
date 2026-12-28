""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--regime", default=ROOT / "priced_results/out/regime.json", type=Path)
ap.add_argument("--submitted", default=ROOT / "figure_data/fig_regime.submitted.json", type=Path)
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_regime.json", type=Path)
ap.add_argument("--rehearsal", action="store_true")
a = ap.parse_args()
source = lambda p: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
if (a.regime.parent / "NOT_A_RECORD").exists() and not a.rehearsal:
    raise SystemExit(f"REFUSED: {a.regime.parent} is a rehearsal (NOT_A_RECORD)")
R = json.loads(a.regime.read_text())
E, old = R["exp1"], json.loads(a.submitted.read_text())
assert R["thresholds"] == [float(old["bounds"][k]["value"]) for k in ("capacity_free_max", "write_dominated_min")]
READINGS = ("compute-dominated", "mixed", "write-dominated", "changes with the cost case")

axes = {}
for axis, title in (("time", "Latency"), ("energy", "Energy")):
    points = [p for p in E["points"] if p.get(axis)]
    count = Counter(p[f"{axis}_reading"] for p in points)
    assert dict(count) == E["by_axis"][axis]["readings"] and len(points) == E["by_axis"][axis]["points"] and set(count) <= set(READINGS)
    if any(not p["writes"] for p in points):
        raise SystemExit("a candidate beyond capacity without a weight write: the regimes do not apply to it, and the figure has no mark for it")

    marks = Counter((p[f"{axis}_reading"], float(f"{p['tiles_per_core']:.4g}"), float(f"{p[axis][1]:.4g}")) for p in points)
    axes[axis] = {"title": title, "candidates": len(points),
                  "series": {r: {"candidates": count[r], "x": [m[1] for m in sorted(marks) if m[0] == r], "ratio": [m[2] for m in sorted(marks) if m[0] == r],
                                 "at_position": [marks[m] for m in sorted(marks) if m[0] == r]} for r in READINGS}}
out = {"name": "fig_regime", "sources": {"regime": source(a.regime), "exploration": E["folder"], "commits": E["commits"], "tolerance": source(a.submitted)},
       "thresholds": R["thresholds"], "tolerance": old["tolerance"]["display"], "candidates": E["candidates"], "axes": axes}
a.out.write_text(json.dumps(out) + "\n")
print("wrote", a.out, "from", E["folder"], E["commits"])
for x in axes.values():
    print(x["title"], x["candidates"], {r: s["candidates"] for r, s in x["series"].items()}, "positions", sum(len(s["x"]) for s in x["series"].values()))
