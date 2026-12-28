""
import json, sys, glob
from pathlib import Path
R = Path("records/revision"); F = Path(sys.argv[1]); D = json.loads(F.read_text()); net = {n["label"]: n for n in D["networks"]}; X = lambda w, c: w / (c * 65536)
def unrolled(tag, single, marks):
    pts, W = {}, set()
    for f in sorted(glob.glob(str(R / f"figure_data/sweep_final/{tag}*.json"))):
        d = json.loads(Path(f).read_text()); W.add(d["weight_cells"]); M = d["M"]; pts.update({p["cores"]: p["passes"] for p in d["points"]})
    (w,) = W; pts[M] = 1; assert set(marks) <= set(pts), (set(marks) - set(pts))
    for c, passes in marks.items(): assert c == M or pts[c] == passes, (c, pts[c], passes)
    return w, [dict(cores=c, x=X(w, c), passes=p, equal=c in marks, chip=False) for c, p in sorted(pts.items(), reverse=True)]
s1 = json.loads((R / "exploration_deployments/hostgrid/s1_rows.json").read_text())["rows"]
assert all(v["verified_for_every_input"]["theorem1"] and v["outputs_differ_from_B0"] in (0, None) and v["images"] == 5000 for v in s1.values())
n = net["DenseNet-BC"]; w, n["unrolled"] = unrolled("u1", None, {s1[b]["cores"]: s1[b]["passes"] for b in ("B0", "B1", "B2")}); n["weights"] = w; n["accuracy"] = s1["B0"]["pct"]
plans = [p for p in json.loads((R / "exploration/final/exp1.json").read_text())["v5_plans"] if p["network"] == "S1" and p["order"] == "shared"]
n["one_copy"] = [dict(cores=c, x=X(w, c), passes=p["passes"], loads=p["writing_passes"], source="exploration/final/exp1.json v5_plans") for p in plans for c in sorted(p["cores"], reverse=True)]
n["one_copy"].sort(key=lambda p: -p["cores"]); a = s1["W05"]; n["one_copy_equal"] = [dict(cores=a["cores"], x=X(w, a["cores"]), passes=a["passes"], loads=a["writing_passes"], row="exploration_deployments/hostgrid W05")]
P = R / "multiplier_width/rows"; done, open_ = {}, []
for b in ("B0", "B1", "B2", "W05"):
    c = P / f"S4.T-INT.b.{b}.256x256/compare.json"
    if c.is_file():
        k = json.loads(c.read_text()); assert k["images"] == 5000 and (b == "B0" or k["reference"]["outputs_differ"] == 0 and k["reference"]["images"] == 5000), (b, k); done[b] = k
    else: open_.append(b)
n = net["PyramidNet-110"]; cores = {"B0": 91243, "B1": 43930, "B2": 10983}; extra = json.loads((R / "multiplier_width_24_bits/plan/B1.json").read_text())["points"] + json.loads((R / "multiplier_width_24_bits/plan/B2.json").read_text())["points"]
pts, W = {91243: 1, **{p["cores"]: p["passes"] for p in extra}}, set()
for f in sorted(glob.glob(str(R / "figure_data/sweep_final/u4*.json"))): d = json.loads(Path(f).read_text()); W.add(d["weight_cells"]); pts.update({p["cores"]: p["passes"] for p in d["points"]})
(w,) = W; n["weights"] = w; n["unrolled"] = [dict(cores=c, x=X(w, c), passes=p, equal=c in {cores[b] for b in done if b in cores}, chip=False) for c, p in sorted(pts.items(), reverse=True)]
n["one_copy_equal"] = [dict(cores=30, x=X(w, 30), passes=26550, loads=56, row="multiplier_width W05, 32-bit multipliers")] if "W05" in done else []
if "B0" in done: n["accuracy"] = 100 * done["B0"]["correct"] / 5000
F.write_text(json.dumps(D, indent=1) + "\n"); print("PyramidNet-110 open:", open_, "accuracy", n["accuracy"])
