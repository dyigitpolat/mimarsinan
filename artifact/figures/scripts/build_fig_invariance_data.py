""
import argparse
import json
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--submitted", default=ROOT / "figure_data/fig_invariance.submitted.json", type=Path)
ap.add_argument("--sweep", default=ROOT / "figure_data/sweep", type=Path)
ap.add_argument("--built", default=ROOT / "half_weights/RESULTS.json", type=Path)
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_invariance.json", type=Path)
a = ap.parse_args()
OLD = json.loads(a.submitted.read_text())
equal = {r["row"] for r in OLD["compared"]["rows"] if r["differing"] == 0}
built = json.loads(a.built.read_text())
built = built if isinstance(built, list) else built.get("rows", built)
NETS = (("C1", "c1", "ResNet-18", "C1.T-INT.b"), ("S1", "s1", "DenseNet-BC", "S1.T-INT.b"), ("S4", "s4", "PyramidNet-110", "S4.T-INT.b"),
        ("ViT", "v", "ViT-Lite-7/4", "ViT.T-VAL8-OP.b-op"))
nets = []
for (key, prefix, label, row), old in zip(NETS, OLD["networks"]):
    points, weights, refused = {}, set(), []
    for f in sorted(a.sweep.glob(prefix + "*.json")):
        d = json.loads(f.read_text())
        weights.add(d["weight_cells"])
        for p in d["points"]:
            if "passes" in p:
                points[p["cores"]] = {"cores": p["cores"], "x": p["weight_overflow"], "passes": p["passes"], "loads": p["loading_passes"], "source": f.name}
            else:
                refused.append({"cores": p["cores"], "why": p.get("refusal", "")[:160]})
    if not points:
        raise SystemExit(f"{label}: no point of the sweep yet")
    (w,) = weights
    unrolled = [{"cores": r["cores"], "x": w / (r["cores"] * (256 * 64 if r["geometry"] == "256x64" else 65536)), "passes": max(1, r["passes"]),
                 "equal": r["row"] in equal or r["budget"] == "B0", "chip": r["geometry"] == "256x64"} for r in old["rows"]]
    checks = [{"cores": b["cores"], "x": b["weight_overflow"], "passes": b["built_passes"], "loads": b["built_writing"], "row": b["row"]}
              for b in built if b["row"].startswith(row + ".W") and b["status"] == "complete" and b["outputs_differ"] == 0]
    nets.append({"label": label, "accuracy": old["accuracy_pct"], "weights": w, "unrolled": unrolled,
                 "one_copy": [points[c] for c in sorted(points, reverse=True)], "one_copy_equal": checks, "refused": refused})
a.out.write_text(json.dumps({"name": "fig_invariance", "networks": nets, "outputs_per_row": OLD["compared"]["outputs_per_row"]}, indent=1) + "\n")
for n in nets:
    print(n["label"], [(p["cores"], round(p["x"], 2), p["passes"], p["loads"]) for p in n["one_copy"]], "equal", [(c["cores"], c["passes"], c["loads"]) for c in n["one_copy_equal"]], "refused", [(r["cores"], r["why"][:60]) for r in n["refused"]])
