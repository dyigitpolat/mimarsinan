""
import glob, json, sys
from pathlib import Path
OV = Path("records/refinement/concurrent_writes"); SH = OV.parent / "barrier_elimination"; rows = []
ORDER = ["ResNet-10 x1", "ResNet-18 (56, 112, 192, 384)", "ResNet-18 x1/sqrt2", "ResNet-18 x1", "ResNet-10 (128, 128, 256, 256)", "ResNet-18 (64, 128, 168, 176)", "ResNet-10 (128, 224, 256, 256)"]; KIND = ["one load", "reloading", "reloading with overlap"]
for pattern, what in ((SH / "deploy/run/rows/*.B8.256x64/shared.json", "barrier_elimination"), (OV / "deploy/run/rows/*/overlap.json", "concurrent_writes/deploy"), (OV / "deploy_paper/run/rows/*/paper.json", "concurrent_writes/deploy_paper")):
    for f in sorted(glob.glob(str(pattern))):
        d = json.load(open(f)); assert d["record"] and d["images"] == 5000 and d["split"] == "development", f; writes = d["program"]["writing passes per batch"]["built"]; w = d["program"].get("bytes written per batch", {}).get("built"); over = (d["pipeline"]["run_in_pass_order"] or {}).get("bytes_beside") is not None
        rows.append(dict(network=d["network"], kind=KIND[0] if not writes else KIND[2] if over else KIND[1], seed=d["seed"], recorded=d["training_record_correct"], deployed=d["deployment_correct"], difference=d["deployment_correct"] - d["training_record_correct"], codes_compared=d["outputs"]["compared"], codes_different=d["outputs"]["differ"], verified_for_every_input=all(v["verified_for_every_input"] for v in d["static_check"].values()), conditions_not_met=[k for k, v in d["conditions"].items() if not v], commit=d["tree"]["commit"][:8], record=what, checkpoint_sha256=d["checkpoint_sha256"]))
rows.sort(key=lambda r: (ORDER.index(r["network"]), KIND.index(r["kind"]), r["seed"])); means = []
for n in ORDER:
    for k in KIND:
        q = [r for r in rows if r["network"] == n and r["kind"] == k]
        if q: a, b = (sum(r[x] for r in q) / len(q) / 50 for x in ("recorded", "deployed")); means.append(dict(network=n, kind=k, seeds=len(q), mean_recorded_percent=a, mean_deployed_percent=b, change_points=b - a, largest_difference=max(abs(r["difference"]) for r in q)))
nets = {(r["network"], r["seed"]): (r["recorded"], r["deployed"]) for r in rows}
for r in rows: assert nets[r["network"], r["seed"]] == (r["recorded"], r["deployed"]), r
total = dict(builds=len(rows), trained_networks=len(nets), equal_counts=sum(a == b for a, b in nets.values()), largest_difference=max(abs(a - b) for a, b in nets.values()), codes_compared=sum(r["codes_compared"] for r in rows), codes_different=sum(r["codes_different"] for r in rows), verified=sum(r["verified_for_every_input"] for r in rows), conditions_not_met=sum(map(len, (r["conditions_not_met"] for r in rows))), largest_change_of_a_five_seed_mean=max((abs(m["change_points"]) for m in means if m["seeds"] == 5), default=None))
json.dump(dict(what=__doc__, total=total, means=means, rows=rows), open(OV / "accuracy_table.json", "w"), indent=1)
sign = lambda x: f"{x:+d}" if x else "0"; md = ["| Network | Plan | Seed | Recorded | Deployed | Difference | Codes compared | Codes different |", "|---|---|---|---|---|---|---|---|"] + [f"| {r['network']} | {r['kind']} | {r['seed']} | {r['recorded']:,} | {r['deployed']:,} | {sign(r['difference'])} | {r['codes_compared']:,} | {r['codes_different']} |" for r in rows]
md += ["", "| Network | Plan | Seeds | Mean recorded (%) | Mean deployed (%) | Change (points) | Largest difference (images) |", "|---|---|---|---|---|---|---|"] + [f"| {m['network']} | {m['kind']} | {m['seeds']} | {m['mean_recorded_percent']:.2f} | {m['mean_deployed_percent']:.2f} | {m['change_points']:+.3f} | {m['largest_difference']} |" for m in means]
(OV / "accuracy_table.md").write_text("\n".join(md) + "\n"); T = {"x1/sqrt2": r"$\times 1/\sqrt{2}$", "x1": r"$\times 1$"}
def tex(n):
    a, _, b = n.partition(" "); return f"{a} {T.get(b, b)}"
(OV / "accuracy_table.tex").write_text("% network & plan & seed & recorded & deployed & difference & codes compared & codes different (accuracy_table.py)\n" + "\n".join(f"{tex(r['network'])} & {r['kind']} & {r['seed']} & {r['recorded']:,} & {r['deployed']:,} & ${sign(r['difference'])}$ & {r['codes_compared']:,} & {r['codes_different']} \\\\" for r in rows) + "\n")
print(json.dumps(total)); [print({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}) for m in means]
