""
import json, glob, hashlib, subprocess, os
from pathlib import Path
PB = Path("records/refinement/best_schedules"); J = lambda p: json.load(open(PB / p)); g = lambda q, k: (lambda x: x[0] if isinstance(x, list) and x else x)((q or {}).get(k)); r4 = lambda x: None if x is None else float(f"{float(x):.5g}")
p1 = J("out/p1_64.json") | J("out/p1_1.json"); SEL = {r["N"]: r for r in J("out/sel_b.json")["rows"]}; FINE = {r["N"]: r for r in J("out/sel_fine.json")["rows"]}; steps = J("out/steps.json")

PR = {(q := json.load(open(f)))["id"]: q for f in glob.glob(str(PB / "out/bar/price/*.json"))}; bars = {}
P1 = {(q := json.load(open(f)))["id"]: q for f in glob.glob(str(PB / "out/price1/*.json"))}
def bar(b, N, x):
    if not x: return None
    if b == 465 and "keys" in x and (c := P1.get(f"R18-w100_N{N}_" + hashlib.sha256(json.dumps(["R18-w100", N, x["keys"], "shared"], sort_keys=True).encode()).hexdigest()[:10], {}).get("k", {}).get("64")): return dict(time=c["time_us"], energy=c["energy_uJ"], priced=True, B=x["B"], D=x["D"])
    i = f"R18-w100_N{N}_b{b}_" + hashlib.sha256(json.dumps(x["keys"], sort_keys=True).encode()).hexdigest()[:10] if "keys" in x else None; c = PR.get(i, {}).get("k", {}).get("64") if i else None
    return dict(time=c["time_us"], energy=c["energy_uJ"], priced=True, B=x["B"], D=x["D"]) if c and c.get("time_us") else dict(time=float(x["t"]), energy=float(x["e"]), priced=False, B=x.get("B"), D=x.get("D"))
for b in (0, 10, 113, 200, 465, 2000):
    rows = [SEL[N] for N in (20, 40, 160, 242, 480, 740)] if b == 465 else J(f"out/bar/w100x_{b}.json")["rows"]
    for r in rows:
        q = r["K"]["64"]; c = {n: {m: bar(b, r["N"], g(q.get(s), m)) for m in ("time", "energy")} for n, s in (("ours", "ours|ext"), ("ours, no layer stays", "ours, no layer stays|ext"), ("S1", "exact partition|lit"), ("S2", "S2"))}
        if r["N"] in (242, 740):
            import cross14
            q14 = cross14.recs(r["N"], 64, b, ("plain",)); f14 = lambda L, m: min(({"time": x["t"], "energy": x["e"], "priced": x["priced"], "B": x["B"], "D": x["D"]} for x in L), key=lambda x: (x[m], x["time"]))
            for n, L in (("ours", q14["ours"]), ("ours, no layer stays", [x for x in q14["ours"] if not x["stay"]]), ("S1", q14["S1"]), ("S2", q14["S2"])):
                for m in ("time", "energy"):
                    if L and (y := f14(L, m))[m] < c[n][m][m] * (1 - 1e-7): c[n][m] = y
        for m in ("time", "energy"): c[f"gain in {m} over the better published one"] = min(c["S1"][m][m], c["S2"][m][m]) / c["ours"][m][m]; c[f"gain in {m} over S1"] = c["S1"][m][m] / c["ours"][m][m]
        bars[f"{b} ns|{r['N']} cores"] = c
f39 = J("out/fronts39.json"); p2 = J("out/p2/table.json"); cd = J("out/cd_result.json"); lit = None
res = dict(what="gain of the exploration per cost metric at equal accuracy", tree=subprocess.run(["git", "-C", "/work/worktrees/tcad-refine", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), built=None, part1=p1, steps=steps, barrier_sweep=bars, part2=p2, part3=cd, accuracy_against_time={k: v for k, v in f39.items()})
res["built"] = "nothing in this package; the plans of barrier_elimination for full width (100.5 us), width 1/sqrt2 (58.4 us) and the filling ResNet-10 (127.1 us) are built and verified there"
(PB / "results.json").write_text(json.dumps(res, indent=0, default=float))

M = ("time", "energy", "edp", "adp"); NAMES = {"MimarSinan": "ours", "published, pipeline of products (S1)": "published_S1", "published, pipeline of samples (S2)": "published_S2_estimate", "greedy partition, S1": "greedy_S1", "one copy, layer by layer, S1": "one_copy_S1", "one copy, layer by layer, S2": "one_copy_S2_estimate", "unrolled": "unrolled", "MimarSinan with COMPASS's search": "ours_with_COMPASS_partition"}
bars_ = {K: {v: {m: {NAMES[n]: dict(value=r4(p1[f"batch {K}|{m}|{v}"]["ratio"][n] * p1[f"batch {K}|{m}|{v}"]["value"]), ratio=r4(p1[f"batch {K}|{m}|{v}"]["ratio"][n]), time_us=r4(x["time"]), energy_uJ=r4(x["energy"]), cores=x["cores"], core_area_mm2=r4(x["area"]), passes=r4(x["passes"]), priced=x["priced"]) for n, x in p1[f"batch {K}|{m}|{v}"]["rows"].items() if n in NAMES} for m in M} for v in ("best core count", "242 cores")} for K in ("64", "1")}
Ns = sorted(SEL); cur = {K: {"cores": Ns, "core_area_mm2": [r4(SEL[N]["area"]) for N in Ns]} | {f"{n}_{m}": [r4(g(SEL[N]["K"][K].get(s), m)[k]) for N in Ns] for n, s in (("ours", "ours|ext"), ("published_S1", "exact partition|lit"), ("published_S2_estimate", "S2")) for m, k in (("time", "t"), ("energy", "e"))} for K in ("64", "1")}
fig = dict(figure="best design per metric", network="full-width ResNet-18, 74.36% on the development split (seed 0), equal for all designs", units=dict(time="us per inference", energy="uJ per inference", edp="uJ us", adp="mm2 us"), note="published_S1: layer copies, partition search, up to 16 overlapping inputs, one load per batch, a barrier after every pass. published_S2_estimate: one barrier per sample and pipeline cycle, feature maps over the DRAM where the 40 KB buffer is too small, our closed form. priced: a price of the toolchain.",
    best_design_per_metric=bars_, curves_over_core_count=cur, steps=[dict(step=s["step"], origin=s["origin"], time_us=r4(s["best"]["time"]["t"]), energy_uJ_of_that_plan=r4(s["best"]["time"]["e"]), least_energy_uJ=r4(s["best"]["energy"]["e"])) for s in steps], barrier_sweep={k: {n: {m: r4(v[n][m][m]) for m in ("time", "energy")} for n in ("ours", "ours, no layer stays", "S1", "S2")} for k, v in bars.items()},
    accuracy_against_time={k: dict(fronts=v["fronts"], gain=v["against published"]) for k, v in f39.items() if "fronts" in v}, planners={n: {k: r4(x["per_s"]) if x and "per_s" in x else None for k, x in v.items()} for n, v in p2["rows"].items()})
(PB / "figdata.json").write_text(json.dumps(fig, indent=0, default=float)); print("written", os.path.getsize(PB / "results.json"), os.path.getsize(PB / "figdata.json"))
for k, v in bars.items(): print(k, {n: (round(v[n]["time"]["time"], 1), round(v[n]["energy"]["energy"], 1), v[n]["time"]["priced"]) for n in ("ours", "S1", "S2")}, {k2: round(x, 3) for k2, x in v.items() if k2.startswith("gain")})
