""
import json, os, glob, hashlib; from pathlib import Path
PB = Path("records/refinement/best_schedules"); SH = PB.parent / "barrier_elimination"; FT = PB.parent / "network_choice"; A0 = json.load(open(SH / "out/accuracy.json")); A0 |= {x["arch"]: x["dev"] / 50 for x in json.load(open(FT / "results.json"))["seed0"]["rows"]}; S = json.load(open(FT / "seeds.json")); A5 = {a: sum(v) / len(v) / 50 for a, v in (S["counts"] | S["reference_counts"]["with_teacher_same_environment"]).items()}
g = lambda q, k: (lambda x: x[0] if isinstance(x, list) and x else x)((q or {}).get(k)); PR = {}; jobs = {}; out = {}; W0 = 1e3 / 2912
for f in glob.glob(str(PB / "out/bar/price/*.json")): r = json.load(open(f)); PR[r["id"]] = r
def pid(a, k, b): return f"{a}_b{b}_" + hashlib.sha256(json.dumps([a, k, b], sort_keys=True).encode()).hexdigest()[:10]
def get(a, b):
    q = json.load(open(PB / f"out/bar/{a}_{b}.json"))["rows"][0]["K"]["64"]; r = {}
    for nm, s in (("ours", "ours|ext"), ("S1", "exact partition|lit"), ("S2", "S2")):
        x = g(q.get(s), "time")
        if not x: continue
        r[nm] = dict(time=float(x["t"]), energy=float(x["e"]), single_load=bool(x.get("once") or (s == "S2" and len(x["groups"]) == 1)), priced=False)
        if "keys" in x:
            i = pid(a, x["keys"], b); jobs[i] = dict(id=i, arch=a, N=242, keys=x["keys"], ks=[64], bar=b); p = PR.get(i); r[nm]["plan"] = i
            if p and p["k"].get("64", {}).get("time_us"): c = p["k"]["64"]; r[nm].update(time=c["time_us"], energy=c["energy_uJ"], priced=True)
    r["published"] = min((dict(r[k], mode=k) for k in ("S1", "S2") if k in r), key=lambda x: x["time"]); return r
def front(P):
    f, top = [], -1
    for a, t, acc in sorted(P, key=lambda p: (p[1], -p[2])):
        if acc > top: f.append((a, t, acc)); top = acc
    return f
at = lambda F, t: max((p[2] for p in F if p[1] <= t * (1 + 1e-9)), default=None); need = lambda F, acc: min((p[1] for p in F if p[2] >= acc - 1e-9), default=None)
for b in (465, 113, 10):
    R = {a: get(a, b) for a in A0 if (PB / f"out/bar/{a}_{b}.json").exists()}
    for lab, ACC in (("seed 0", A0), ("mean of seeds 1 to 5", A5)):
        if not any(a in ACC for a in R): continue
        F = {s: front([(a, R[a][s]["time"], ACC[a]) for a in R if a in ACC]) for s in ("ours", "published", "S1")}; res = dict(networks=sum(a in ACC for a in R), fronts={s: [dict(network=a, time=t, accuracy=c, energy=R[a][s]["energy"], single_load=R[a][s]["single_load"], mode=R[a][s].get("mode"), priced=R[a][s]["priced"]) for a, t, c in f] for s, f in F.items()})
        for base in ("published", "S1"):
            ts = sorted({p[1] for p in F["ours"]} | {p[1] for p in F[base]}); lo = max(F["ours"][0][1], F[base][0][1]); d = [(t, at(F["ours"], t) - at(F[base], t)) for t in ts if t >= lo]; hi = max(F["ours"][-1][1], F[base][-1][1]); area = sum((min(t2, hi) - t) * v for (t, v), (t2, _v) in zip(d, d[1:])) / (hi - lo) if hi > lo else 0
            q = [(c, need(F[base], c) / need(F["ours"], c), a) for a, _t, c in F[base]]; v = sorted(x[1] for x in q); res[f"against {base}"] = dict(accuracy_gain_at_equal_time=dict(steps=d, greatest=max(d, key=lambda x: x[1]), least=min(d, key=lambda x: x[1]), mean_over_time=area), time_ratio_at_equal_accuracy=dict(points=q, median=v[len(v) // 2], least=v[0], greatest=v[-1]))
        per = sorted((R[a]["published"]["time"] / R[a]["ours"]["time"], a) for a in R if a in ACC); res["speedup_per_network"] = dict(least=per[0], median=per[len(per) // 2], greatest=per[-1]); out[f"{b} ns|{lab}"] = res
        print(b, lab, res["networks"], "ours", [(p["network"], round(p["time"], 1), round(p["accuracy"], 2)) for p in res["fronts"]["ours"]]); print("    published", [(p["network"], round(p["time"], 1), round(p["accuracy"], 2), p["mode"], "one load" if p["single_load"] else "reloads") for p in res["fronts"]["published"]])
        z = res["against published"]; print("    gain pp", {k: (round(v[0], 1), round(v[1], 2)) if isinstance(v, tuple) else round(v, 2) for k, v in z["accuracy_gain_at_equal_time"].items() if k != "steps"}, "time ratio", {k: round(v, 2) for k, v in z["time_ratio_at_equal_accuracy"].items() if k != "points"}, "per network", [(round(v[0], 2), v[1]) for v in res["speedup_per_network"].values()])
    out[f"{b} ns|networks"] = {a: dict(R[a], accuracy_seed0=A0[a], accuracy_mean5=A5.get(a)) for a in R}
(PB / "out/fronts39.json").write_text(json.dumps(out, indent=0)); J = [j for i, j in jobs.items() if i not in PR]; (PB / "out/fronts39_jobs.json").write_text(json.dumps(J)); print(len(J), "plans to price")
