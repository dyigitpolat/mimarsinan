""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--fronts", default=ROOT / "filling_networks/FRONTS.json", type=Path)
ap.add_argument("--gains", default=ROOT / "filling_networks/results.json", type=Path)
ap.add_argument("--reading", default="with_teacher_same_environment")
ap.add_argument("--split", default="development")
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_samearea.json", type=Path)
a = ap.parse_args()

F = json.loads(a.fronts.read_text())
sha = hashlib.sha256(a.fronts.read_bytes()).hexdigest()[:12]
AXES = {"time": "time_us", "energy": "energy_uJ"}
main = F["fronts"]["main"]


def steps(side, axis):
    pts = sorted((m[AXES[axis]], m["accuracy"], m["network"]) for m in side["front"])
    return {"x": [p[0] for p in pts], "y": [p[1] for p in pts], "network": [p[2] for p in pts]}


def members(side, axis):
    pts = [m for part in ("front", "off_the_front") for m in side[part]]
    return {"x": [m[AXES[axis]] for m in pts], "y": [m["accuracy"] for m in pts], "network": [m["network"] for m in pts]}


panels = {}
for axis in AXES:
    single = {b: steps(main[b]["one"][axis]["load_once"], axis) for b in ("K64", "K16", "K1")}
    if not single["K64"] == single["K16"] == single["K1"]:
        raise SystemExit(f"{axis}: the single-pass front depends on the batch, so one line cannot draw it")
    panels[axis] = {
        "single": single["K64"], "single_members": members(main["K64"]["one"][axis]["load_once"], axis),
        "multi": {b[1:]: steps(main[b]["one"][axis]["rewriting"], axis) for b in ("K64", "K16", "K1")},
        "source": f"FRONTS.json {sha} fronts/main/K*/one/{axis}"}

n = F["abstract"]["numbers"]
half = next(m for m in main["K64"]["one"]["time"]["load_once"]["front"] if m["network"] == "ResNet-18 x1/2")
marks = {
    "fill": {"name": n["once"]["network"], "acc": n["once"]["accuracy_seed0"], "time": n["once"]["time_us"], "energy": n["once"]["energy_uJ"]},
    "half": {"name": half["network"], "acc": half["accuracy"], "time": half["time_us"], "energy": half["energy_uJ"]},
    "x07": {"name": n["x07"]["network"], "acc": n["x07"]["accuracy_seed0"], "time": n["x07"]["time_us"], "energy": n["x07"]["energy_uJ"]},
    "x1": {"name": n["x1"]["network"], "acc": n["x1"]["accuracy_seed0"], "time": n["x1"]["time_us"], "energy": n["x1"]["energy_uJ"]}}
ratios = {k: {ax: marks[k][ax] / marks["fill"][ax] for ax in AXES} for k in ("x07", "x1")}

G = json.loads(a.gains.read_text())["five_seeds"]
counts = G["counts"][a.reading]
images = 5000 if a.split == "development" else 10000
T95 = 2.131846786


def gain(net, base):
    d = [100.0 * (p - q) / images for p, q in zip(counts[net], counts[base])]
    m = sum(d) / len(d)
    sd = (sum((v - m) ** 2 for v in d) / (len(d) - 1)) ** 0.5
    return {"seeds": d, "mean": m, "lower": m - T95 * sd / len(d) ** 0.5}


fill = next(k for k in counts if k.startswith("R10-s"))
gains = {"x1_over_fill": gain("R18-w100", fill), "x07_over_fill": gain("R18-w071", fill),
         "x1_over_half": gain("R18-w100", "R18-w050")}
rec = G["gains"][f"R18-w100 over {fill}"][a.reading]
assert abs(rec["mean_pp"] - gains["x1_over_fill"]["mean"]) < 1e-9 and abs(rec["lower_pp"] - gains["x1_over_fill"]["lower"]) < 1e-6

a.out.write_text(json.dumps({
    "figure": "fig_samearea", "split": a.split, "reading": a.reading, "panels": panels, "marks": marks, "ratios": ratios,
    "gains": gains, "sources": {"fronts": [str(a.fronts), sha], "gains": [str(a.gains), hashlib.sha256(a.gains.read_bytes()).hexdigest()[:12]]},
}, indent=1) + "\n")
print(json.dumps(ratios), {k: (round(v["mean"], 2), round(v["lower"], 2)) for k, v in gains.items()})
