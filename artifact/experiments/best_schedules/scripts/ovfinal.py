""
import json, glob, sys, hashlib; from pathlib import Path
PB = Path("records/refinement/best_schedules"); J = lambda p: json.load(open(PB / p)); TOL = .005; area = lambda N: .34 + .1154 * N + .0826 * -(-N // 4)
P1 = {}; PO = {}; PN = {}; PC = {}
for d, D in (("out/price1", P1), ("out/ov/price", PO), ("out/bar/price", PN), ("out/cd/price", PC)):
    for f in glob.glob(str(PB / d / "*.json")): r = json.load(open(f)); D[r["id"]] = r
h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:10]
def price(a, N, K, x, b=465):
    ""
    if "keys" not in x: return None
    k = x["keys"]; c = [PO.get(f"{a}_N{N}_b{b}_" + h([a, N, k, b]))]
    if b == 465: c += [P1.get(f"{a}_N{N}_" + h([a, N, k, "shared"])), PC.get(f"{a}_N{N}_" + h([a, N, k, "shared"]))]
    c += [PN.get(f"{a}_b{b}_" + h([a, k, b])), PN.get(f"R18-w100_N{N}_b{b}_" + h(k)) if a == "R18-w100" else None]
    for r in c:
        v = r and r.get("k", {}).get(str(K))
        if v and v.get("time_us") and v.get("energy_uJ"): return v
def rec(a, N, K, x, src, b=465):
    v = price(a, N, K, x, b); r = dict(t=float(x["t"]), e=float(x["e"]), N=N, area=area(N), B=x.get("B"), D=x.get("D"), opt=x.get("opt", ""), stay=len(x.get("stay") or []), once=bool(x.get("once")), groups=len(x["groups"]), passes=float(x["passes"]), barriers=float(x["barriers"]), src=src, priced=False)
    if v: r.update(t=v["time_us"], e=v["energy_uJ"], area=v["area_mm2"] or area(N), priced=True, passes=v["passes"], barriers=v["barriers"], loads=v["writing"])
    return r
def choose(R):
    if not R: return {}
    lt = min(R, key=lambda r: (r["t"], r["e"])); return dict(time=min((r for r in R if r["t"] <= (1 + TOL) * lt["t"]), key=lambda r: (r["e"], r["t"])), strict=lt, energy=min(R, key=lambda r: (r["e"], r["t"])), edp=min(R, key=lambda r: (r["t"] * r["e"], r["t"])))
lst = lambda q: [x for v in (q or {}).values() for x in (v if isinstance(v, list) else [v])]
def joined(a, N, K, over, plain, b=465):
    ""
    o = {}
    for side, so, sp in (("ours", "ours", ("ours|ext", "ours, no layer stays|ext", "one load|ext")), ("S1", "S1", ("exact partition|lit",)), ("S2", "S2", ("S2",)), ("S1 greedy", "S1 greedy", ("greedy|lit",)), ("S2 greedy", "S2 greedy", ("S2 greedy",)), ("S1 one copy", "S1 layer", ("layer|lit",)), ("S2 one copy", "S2 layer", ("S2 layer",)), ("ours, greedy partition", "ours, greedy partition", ("greedy|ext",)), ("ours, published partition and copies", "ours, published partition", ()), ("ours, one copy, layer by layer", "ours, one copy, layer by layer", ("layer|ext",))):
        R = [rec(a, N, K, x, "overlap", b) for x in lst((over or {}).get(so))] + [rec(a, N, K, x, "plain", b) for s in sp for x in lst((plain or {}).get(s))]
        if side.startswith("ours") and any(r["priced"] for r in R): R = [r for r in R if r["priced"]]
        if R: o[side] = R
    if a == "R18-w100":
        import cross14
        x = cross14.recs(N, K, b)
        for s in ("ours", "S1", "S2"):
            if x[s]: o[s] = [r for r in o.get(s, []) if r["priced"] or s != "ours"] + x[s]
    elif N == 242 and K == 64: o["ours"] = o.get("ours", []) + deepn(a, b)
    return o
def deepn(a, b):
    ""
    f = PB / f"out/deepn/{a}_{b}.json"; R = []
    if f.exists():
        from collect14 import h as h14
        for x in {json.dumps(x["keys"], sort_keys=True): x for L in json.load(open(f))["plans"].values() for x in L}.values():
            g = PB / f"out/p14/nets/{a}_{b}_{h14([a, 242, x['keys']])}.json"
            if g.exists() and (v := json.load(open(g))["bar"].get(str(b), {}).get("64")) and v.get("time_us"): R.append({**rec(a, 242, 64, x, "plain", b), "t": v["time_us"], "e": v["energy_uJ"], "priced": True, "loads": v["writing"]})
    return R
val = dict(time=lambda r: r["t"], strict=lambda r: r["t"], energy=lambda r: r["e"], edp=lambda r: r["t"] * r["e"], adp=lambda r: r["t"] * r["area"])
def pick(R, m): c = choose(R); return c["strict"] if m == "adp" else c[m]
SID = ("S1", "S2", "S1 greedy", "S2 greedy", "S1 one copy", "S2 one copy", "ours, published partition and copies", "ours, greedy partition", "ours, one copy, layer by layer")
if __name__ == "__main__" and sys.argv[1] == "p1":
    OV = {r["N"]: r["K"] for r in J("out/ov/p1.json")["rows"]}
    for r in J("out/ov/w7/p1.json")["rows"]: [OV[r["N"]][K][s].update({m + ", seven weights": x for m, x in v.items()}) for K, q in r["K"].items() for s, v in q.items()]
    PL = {r["N"]: r["K"] for r in J("out/sel_b.json")["rows"]}; [PL.__setitem__(r["N"], {K: {**PL[r["N"]][K], **q} for K, q in r["K"].items()}) for r in J("out/sel_fine.json")["rows"]]; out = {}
    from p1un import unrolled
    for K in ("64", "1"):
        T = {N: joined("R18-w100", N, int(K), OV[N][K], PL[N][K]) for N in OV}
        for m in val:
            b = {s: min((val[m](pick(T[N][s], m)), N) for N in T if s in T[N]) for s in ("ours",) + SID}
            for view, N in (("best core count", b["ours"][1]), ("242 cores", 242)):
                o = pick(T[N]["ours"], m); v0 = val[m](o); rows = {s: pick(T[N][s], m) for s in SID if s in T[N]}; pub = min((val[m](rows[s]), s) for s in ("S1", "S2")); u = unrolled(N, int(K)); q = dict(ours=o, value=v0, rows=rows, factor={s: val[m](r) / v0 for s, r in rows.items()}, published=dict(mode=pub[1], factor=pub[0] / v0), unrolled=u and dict(plan=u, factor=val[m](u) / v0)); own = min(b["S1"], b["S2"]); q["published on its own best chip"] = dict(cores=own[1], mode="S1" if own == b["S1"] else "S2", factor=own[0] / b["ours"][0]); out[f"batch {K}|{m}|{view}"] = q
                print(f"{K:3s} {m:7s} {view:16s} ours t {o['t']:.1f} e {o['e']:.1f} N {N} A {o['area']:.1f} P {o['passes']:.0f} bar {o['barriers']:.0f} B{o['B']} D{o['D']} {o['opt'] or '-'} stay {o['stay']} {'price' if o['priced'] else 'EST'} | pub {pub[1]} {pub[0] / v0:.2f} |", " ".join(f"{s}:{x:.2f}" for s, x in q["factor"].items()), f"unrolled:{q['unrolled']['factor']:.1f}" if u else "", "| own chip", {k: (round(x, 2) if isinstance(x, float) else x) for k, x in q["published on its own best chip"].items()})
        out[f"batch {K}|curve"] = {N: {s: {m: dict(t=pick(T[N][s], m)["t"], e=pick(T[N][s], m)["e"], priced=pick(T[N][s], m)["priced"]) for m in ("time", "strict", "energy", "edp")} for s in ("ours", "S1", "S2")} for N in T}
        N = min(T); out[f"batch {K}|least area"] = {s: {m: dict(t=pick(r, m)["t"], e=pick(r, m)["e"], priced=pick(r, m)["priced"]) for m in ("strict", "energy")} for s, r in T[N].items()}; print(K, "19 cores", {s: (round(v["strict"]["t"], 1), round(v["energy"]["e"], 1), v["strict"]["priced"]) for s, v in out[f"batch {K}|least area"].items()})
        for N in (19, 40, 80, 120, 160, 242, 400, 740): print("   curve", K, N, {s: (round(pick(T[N][s], "strict")["t"], 1), round(pick(T[N][s], "energy")["e"], 1), pick(T[N][s], "strict")["opt"]) for s in ("ours", "S1", "S2")})
    (PB / "out/ov/final_p1.json").write_text(json.dumps(out, indent=0))
if __name__ == "__main__" and sys.argv[1] == "bar":
    out = {}
    for b in (0, 10, 113, 200, 465, 2000):
        OV = {r["N"]: r["K"] for r in J("out/ov/p1.json" if b == 465 else f"out/ov/bar/w100_{b}.json")["rows"]}; PL = {r["N"]: r["K"] for r in J("out/sel_b.json" if b == 465 else f"out/bar/w100x_{b}.json")["rows"]}
        for N in (242, 740):
            T = joined("R18-w100", N, 64, OV[N]["64"], PL[N]["64"], b); r = {s: {m: pick(T[s], m) for m in ("time", "strict", "energy")} for s in ("ours", "S1", "S2")}; g = {m: min(val[m](r[s][m]) for s in ("S1", "S2")) / val[m](r["ours"][m]) for m in ("strict", "energy")}; out[f"{b} ns|{N} cores"] = dict(sides=r, gain=g); print(b, N, {s: (round(v["strict"]["t"], 1), round(v["energy"]["e"], 1), v["strict"]["opt"] or ("stay" if v["strict"]["stay"] else "plain"), f"D{v['strict']['D']}", v["strict"]["priced"]) for s, v in r.items()}, {m: round(x, 2) for m, x in g.items()})
    (PB / "out/ov/final_bar.json").write_text(json.dumps(out, indent=0))
if __name__ == "__main__" and sys.argv[1] == "nets":
    FT = PB.parent / "network_choice"; A0 = json.load(open(PB.parent / "barrier_elimination/out/accuracy.json")); A0 |= {x["arch"]: x["dev"] / 50 for x in json.load(open(FT / "results.json"))["seed0"]["rows"]}; S = json.load(open(FT / "seeds.json")); A5 = {a: sum(v) / len(v) / 50 for a, v in (S["counts"] | S["reference_counts"]["with_teacher_same_environment"]).items()}; out = {}
    def front(P):
        f, top = [], -1
        for a, t, c in sorted(P, key=lambda p: (p[1], -p[2])):
            if c > top: f.append((a, t, c)); top = c
        return f
    at = lambda F, t: max((p[2] for p in F if p[1] <= t * (1 + 1e-9)), default=None); need = lambda F, c: min((p[1] for p in F if p[2] >= c - 1e-9), default=None)
    for b in (465, 113, 10):
        R = {}
        for a in A0:
            f = PB / f"out/ov/nets3/{a}_{b}.json"
            if f.exists(): T = joined(a, 242, 64, json.load(open(f))["rows"][0]["K"]["64"], J(f"out/bar/{a}_{b}.json")["rows"][0]["K"]["64"], b); R[a] = {s: {m: pick(T[s], m) for m in ("time", "strict")} for s in ("ours", "S1", "S2")}; R[a]["published"] = {m: min((dict(R[a][s][m], mode=s) for s in ("S1", "S2")), key=lambda r: r["t"]) for m in ("time", "strict")}
        for lab, A in (("seed 0", A0), ("mean of seeds 1 to 5", A5)):
            for m in ("time", "strict"):
                F = {s: front([(a, R[a][s][m]["t"], A[a]) for a in R if a in A]) for s in ("ours", "published", "S1")}; ts = sorted({p[1] for p in F["ours"] + F["published"]}); lo, hi = max(F["ours"][0][1], F["published"][0][1]), max(F["ours"][-1][1], F["published"][-1][1]); d = [(t, at(F["ours"], t) - at(F["published"], t)) for t in ts if t >= lo]; mean = sum((min(t2, hi) - t) * v for (t, v), (t2, _w) in zip(d, d[1:])) / (hi - lo); q = [(c, need(F["published"], c) / need(F["ours"], c), a) for a, _t, c in F["published"]]; v = sorted(x[1] for x in q); en = [(c, R[a]["published"][m]["e"] / next(R[o]["ours"][m]["e"] for o, _t, c2 in F["ours"] if c2 >= c - 1e-9)) for a, _t, c in F["published"]]
                out[f"{b} ns|{lab}|{m}"] = dict(networks=sum(a in A for a in R), fronts={s: [dict(network=a, time=t, accuracy=c, energy=R[a][s if s != "S1" else "S1"][m]["e"], one_load=R[a][s][m]["once"], opt=R[a][s][m]["opt"], stay=R[a][s][m]["stay"], mode=R[a][s][m].get("mode"), priced=R[a][s][m]["priced"]) for a, t, c in f] for s, f in F.items()}, accuracy_gain=dict(steps=d, greatest=max(d, key=lambda x: x[1]), mean_over_time=mean), time_ratio=dict(points=q, least=v[0], median=v[len(v) // 2], greatest=v[-1]), energy_ratio=en)
                if m == "time": print(b, lab, len(R), "ours", [(a, round(t, 1), round(c, 2), R[a]["ours"][m]["opt"] or ("stay" if R[a]["ours"][m]["stay"] else "one" if R[a]["ours"][m]["once"] else "")) for a, t, c in F["ours"]], "\n     pub", [(a, round(t, 1), round(c, 2), R[a]["published"][m]["mode"], "one" if R[a]["published"][m]["once"] else "") for a, t, c in F["published"]], "\n     ratio", round(v[0], 2), round(v[len(v) // 2], 2), round(v[-1], 2), "gain pp mean", round(mean, 2), "max", [round(x, 2) for x in max(d, key=lambda x: x[1])], "energy ratio", [round(x[1], 2) for x in en])
        out[f"{b} ns|networks"] = {a: dict(R[a], accuracy_seed0=A0[a], accuracy_mean5=A5.get(a)) for a in R}; per = sorted((R[a]["published"]["strict"]["t"] / R[a]["ours"]["strict"]["t"], a) for a in R); out[f"{b} ns|per network"] = per; print("     per network", [(round(x, 2), a) for x, a in (per[0], per[len(per) // 2], per[-1])], "modes", {k: sum(R[a]["published"]["strict"]["mode"] == k for a in R) for k in ("S1", "S2")}, "unpriced", sum(not R[a]["ours"]["time"]["priced"] for a in R))
    (PB / "out/ov/final_nets.json").write_text(json.dumps(out, indent=0))
