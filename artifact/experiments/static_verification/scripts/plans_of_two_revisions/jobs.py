import json, glob
from pathlib import Path
P = Path("records/revision"); H = P / "schedule_order/compare"; pairs = {}
for f in glob.glob(str(P / "exploration/out/results/pairs/*.json")): r = json.load(open(f)); pairs[f"{r['network']}@{r['chip']}"] = r.get("M1")
(H / "m1.json").write_text(json.dumps(pairs, indent=0)); T = json.load(open(P / "exploration/timing.json"))["networks"]; jobs = []
def add(group, name, est, cap): jobs.append(dict(id=f"{group}__{name.replace('@', '__')}", group=group, name=name, est_s=round(est), cap=cap))
for name in sorted(pairs):
    n, c = name.split("@"); t = T[n]; add("explore", name, t["pair_s"] + t["design_s"] * (1 - t["price_share"]), t["mem_gb"] + 1)
for n, cap in (("r18", 5), ("vgg", 24)):
    for c in (256, 576): add("f4", f"{n}@{c}", 900, cap)
W = ("layout", "pack", "schedule", "quantize", "convert")
for r in json.load(open(P / "classifier_deployments/roster.json")):
    if not r["converts"]: continue
    for g in ("integer", "neurram"):
        f = P / f"classifier_deployments/out/0ed6a390/rows/{g}__{r['network']}__{r['side']}.json"; row = json.load(open(f)) if f.exists() else None
        est = sum(v for k, v in row["steps"].items() if k.split()[0] in W) if row else 600
        pk = max([v for k, v in row.get("peak_gib_after", {}).items() if k.split()[0] in W] or [6]) if row else (16 if "vit" in r["network"] else 10)
        add(g, f"{r['network']}@{r['side']}", 1.5 * est, max(3, int(1.35 * pk + 2)))
add("real", "regnet_x_8gf@224", 900, 10)
(H / "jobs.json").write_text(json.dumps(jobs, indent=0)); print(len(jobs), round(sum(j["est_s"] for j in jobs) / 3600, 1), "h", max(j["cap"] for j in jobs), {g: sum(j["group"] == g for j in jobs) for g in ("explore", "f4", "integer", "neurram", "real")})
