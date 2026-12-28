""
import hashlib, json, subprocess, sys
from pathlib import Path
R = Path("records/revision"); out = Path(sys.argv[1]); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
P = json.loads((R / "equal_area/out/fig_samearea.json").read_text()); G = R / "figure_data/gains_test.json"; C = json.loads(G.read_text())["five_seeds"]; N = C["counts"]["third_evaluation"]
fill = next(k for k in N if k.startswith("R10-s")); T95 = 2.131846786
def gain(net, base):
    d = [100.0 * (p - q) / 10000 for p, q in zip(N[net], N[base])]; m = sum(d) / len(d)
    return {"seeds": d, "mean": m, "lower": m - T95 * (sum((v - m) ** 2 for v in d) / (len(d) - 1) / len(d)) ** 0.5}
P["gains"] = {"x1_over_fill": gain("R18-w100", fill), "x07_over_fill": gain("R18-w071", fill), "x1_over_half": gain("R18-w100", "R18-w050")}
rec = next(iter(C["gains"].values()))["third_evaluation"]
assert abs(rec["mean_pp"] - P["gains"]["x1_over_fill"]["mean"]) < 1e-9 and abs(rec["lower_pp"] - P["gains"]["x1_over_fill"]["lower"]) < 1e-6
for ax in P["panels"].values():
    assert ax["single"]["64"] == ax["single"]["16"], "one line cannot draw batches 64 and 16"
P["split"], P["reading"], P["sources"]["gains"] = "test", "third_evaluation", [str(G), sha(G)]
out.write_text(json.dumps(P, indent=1) + "\n"); print(P["ratios"], {k: (round(v["mean"], 2), round(v["lower"], 2)) for k, v in P["gains"].items()})
