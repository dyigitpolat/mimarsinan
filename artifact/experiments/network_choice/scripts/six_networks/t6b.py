""
import sys, re; from t6lib import *; RE = [a for a, s in SIX if s == "reload"]
WS = lambda: sorted((float(p.name[1:]), p) for p in T6.glob("w*") if p.is_dir())
def mkj(x, w, N, tag): return dict(id=f"{tag}_{x['id']}", arch=x["arch"], N=N, side="rewrite", keys=dict(x["keys"], max_schedule_passes=131072), B=x["B"], ks=[64], points=[[N0[0], 465.0, w]])
if sys.argv[1] == "jobs":
    J = []
    if sys.argv[2] == "c": J = [mkj(x, N0[2], 169, "c") for a in RE for x in json.load(open(T6 / f"N169/jobs_{a}_N169.json"))]
    else:
        for w, d in WS():
            for a in RE:
                f = d / f"jobs_{a}_N242.json"
                if f.exists(): J += [mkj(x, w, 242, f"b{w:g}") for x in json.load(open(f))[:5]]
        done = {p.stem for p in (T6 / "price_b").glob("*.json")}; J = [j for j in J if j["id"] not in done]
    json.dump(J, open(T6 / f"jobs_{sys.argv[2]}.json", "w")); chunks(J, T6 / f"chunks_{sys.argv[2]}", 4); print(len(J))
elif sys.argv[1] == "show":
    A = json.load(open(T6 / "a.json")); s64 = {a: A[a]["batches"]["64"]["chosen"] for a in A}; P = read(T6 / "price_b");
    for a in RE:
        R = P.get((a, "rewrite"), []); O = {}
        for w in sorted({r["write"] for r in R}): c, l = rule([r for r in R if r["write"] == w]); O[w] = c; print(name(a), w, round(c["time_us"], 2), round(c["energy_uJ"], 1), "least", round(l["time_us"], 2), "loads", c["loads"], "| over", {name(b): round(c["time_us"] / s64[b]["time_us"], 3) for b in ("R18-s64_128_168_176", "R10-s128_224_256_256")})
    if (T6 / "price_c").exists():
        P = read(T6 / "price_c")
        for a in RE:
            if (a, "rewrite") in P: c, l = rule(P[a, "rewrite"]); print("169 cores", name(a), round(c["time_us"], 2), round(c["energy_uJ"], 1), "least", round(l["time_us"], 2), "loads", c["loads"], "over 242:", round(c["time_us"] / s64[a]["time_us"], 3))
elif sys.argv[1] == "collect":
    A = json.load(open(T6 / "a.json")); s64 = {a: A[a]["batches"]["64"]["chosen"] for a in A}; P = read(T6 / "price_b"); Wt = {}
    for a in RE:
        c = s64[a]; Wt[a] = {"0.343407": dict(time_us=c["time_us"], energy_uJ=c["energy_uJ"], plan=c["plan"])}
        for w in sorted({r["write"] for r in P[a, "rewrite"]}): c, l = rule([r for r in P[a, "rewrite"] if r["write"] == w]); Wt[a][f"{w:g}"] = dict(time_us=c["time_us"], energy_uJ=c["energy_uJ"], plan=c["plan"], least_time_us=l["time_us"], least_energy_uJ=l["energy_uJ"], loads=c["loads"])
    part = {"R10-w100": "R18-s64_128_168_176", "R18-s56_112_192_384": "R10-s128_128_256_256", "R18-w100": "R10-s128_224_256_256"}; be = {}
    for k, a in (("x1", "R18-w100"), ("x10", "R10-w100")):
        t = s64[part[a]]["time_us"]; L = sorted((float(w), v["time_us"]) for w, v in Wt[a].items()); (w0, t0), (w1, t1) = next((x, y) for x, y in zip(L, L[1:]) if x[1] < t <= y[1]); be[k] = w0 + (t - t0) / (t1 - t0) * (w1 - w0); print("break-even", name(a), "against", name(part[a]), round(be[k], 3), "between", (w0, round(t0, 2)), (w1, round(t1, 2)), "partner", round(t, 2))
    Q = read(T6 / "price_c"); C = {}
    for a in RE: c, l = rule(Q[a, "rewrite"]); C[a] = dict(time_us=c["time_us"], energy_uJ=c["energy_uJ"], plan=c["plan"], loads=c["loads"], least_time_us=l["time_us"], partner=name(part[a]), over_partner_time=c["time_us"] / s64[part[a]]["time_us"], over_partner_energy=c["energy_uJ"] / s64[part[a]]["energy_uJ"], over_242_cores=c["time_us"] / s64[a]["time_us"])
    d = C["R18-s56_112_192_384"]["time_us"]; grid = ["0.343407", "0.5", "1", "2", "5", "10", "20", "40", "80"]; json.dump(dict(grid=grid, write=Wt, break_even_ns_per_byte=be, partners={a: name(b) for a, b in part.items()}, cores169=C, d169_text=f"ResNet-18$^{{\\mathrm{{d}}}}$ takes {d:.1f}\\,$\\mu$s, so it misses the limit of 58.4\\,$\\mu$s on 169 cores."), open(T6 / "b.json", "w"), indent=1); print(C)
