""
import json, sys, importlib.util
from pathlib import Path
F = Path(__file__).resolve().parents[1]; sys.argv = ["fronts.py", "x"]; s = importlib.util.spec_from_file_location("fr", F / "scripts/fronts.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
D = json.load(open(F / "seeds.json")); PAIRS = Path("records/06_build/headline_v46_pairs"); sys.path.insert(0, str(PAIRS)); from pairs_stats import paired
C = dict(D["counts"]); C.update(D["reference_counts"]["with_teacher_same_environment"])
for a in ("R18-w035", "R10-w050"): C[a] = [json.loads((PAIRS / f"s{x}/runs/Q-{a}-b4444/result.json").read_text())["qat_val_correct"] for x in range(1, 6)]
MEAN = {a: sum(v) / 250 for a, v in C.items()}; out = dict(means={a: round(v, 3) for a, v in MEAN.items()}, readings={})
for K in (64, 16, 1):
    one = {a: m.best(a, "none", K, "time") for a in MEAN if a in m.ONE}; mul = {a: m.best(a, "one", K, "time") for a in MEAN if a in m.MUL}; R = {}
    def front(S, ax):
        o, top = [], -1
        for a, p in sorted(S.items(), key=lambda v: ((v[1].t0 if ax == "time" else v[1].e0), -MEAN[v[0]])):
            if MEAN[a] > top + 1e-9: o.append((m.name(a), round(p.t0 if ax == "time" else p.e0, 2), round(MEAN[a], 2))); top = MEAN[a]
        return o
    for ax in ("time", "energy"): B = lambda st, S: {a: m.best(a, st, K, ax) for a in S}; R[f"front {ax}"] = dict(single=front(B("none", one), ax), multi=front(B("one", mul), ax))
    for M in ("R18-w071", "R18-w100"):
        r = mul[M]; rows = []
        for a, p in sorted(one.items(), key=lambda v: v[1].t0):
            q = paired([x - y for x, y in zip(C[M], C[a])], total=5000); rows.append(dict(network=m.name(a), arch=a, time_us=p.t0, energy_uJ=p.e0, mean=round(MEAN[a], 2), reloading_minus_single_pp=round(q["mean_pp"], 2), sd_pp=round(q["sd_pp"], 2), lower_pp=round(q["lower_pp"], 2), time_ratio=round(r.t0 / p.t0, 3), energy_ratio=round(r.e0 / p.e0, 3)))
        pick = lambda f: next((x for x in rows if f(x)), None); le = [x for x in rows if x["time_us"] <= r.t0]
        R[M] = dict(time_us=r.t0, energy_uJ=r.e0, mean=round(MEAN[M], 2), pairs=rows, a_fastest_with_mean_not_below=pick(lambda x: MEAN[x["arch"]] >= MEAN[M] - 1e-9), b_fastest_not_shown_less_accurate=pick(lambda x: x["lower_pp"] <= 0), best_at_equal_time=max(le, key=lambda x: x["mean"]) if le else None)
    for ax in ("time", "energy"):
        ev = sorted([(x[1], "single", x[2]) for x in R[f"front {ax}"]["single"]] + [(x[1], "multi", x[2]) for x in R[f"front {ax}"]["multi"]]); a = b = None; L = []
        for x, w, y in ev:
            if w == "single": a = y
            else: b = y
            if a is not None and b is not None: L.append((x, round(b - a, 2)))
        R[f"lead {ax}"] = L
    r = m.best("R10-w100", "one", K, "time"); R["ResNet-10 x1 reloading (read after the fact)"] = dict(time_us=r.t0, energy_uJ=r.e0, mean=round(MEAN["R10-w100"], 2), pairs={m.name(a): dict(paired_pp=round((q := paired([x - y for x, y in zip(C["R10-w100"], C[a])], total=5000))["mean_pp"], 2), sd_pp=round(q["sd_pp"], 2), lower_pp=round(q["lower_pp"], 2), time_ratio=round(r.t0 / p.t0, 3), energy_ratio=round(r.e0 / p.e0, 3)) for a, p in one.items() if p.t0 > 34})
    out["readings"][f"batch {K}"] = R
json.dump(out, open(F / "seedfront.json", "w"), indent=1); R = out["readings"]["batch 64"]
for k in ("front time", "front energy"): print(k, R[k])
for M in ("R18-w071", "R18-w100"):
    print(M, round(R[M]["time_us"], 2), round(R[M]["energy_uJ"], 1), R[M]["mean"])
    for x in R[M]["pairs"]: print("   ", x["network"], round(x["time_us"], 1), round(x["energy_uJ"], 1), x["mean"], "diff", x["reloading_minus_single_pp"], "SD", x["sd_pp"], "lower", x["lower_pp"], "ratios", x["time_ratio"], x["energy_ratio"])
    print("  (a)", R[M]["a_fastest_with_mean_not_below"] and R[M]["a_fastest_with_mean_not_below"]["network"], "(b)", R[M]["b_fastest_not_shown_less_accurate"] and R[M]["b_fastest_not_shown_less_accurate"]["network"], "best at equal time", R[M]["best_at_equal_time"] and (R[M]["best_at_equal_time"]["network"], R[M]["best_at_equal_time"]["reloading_minus_single_pp"]))
