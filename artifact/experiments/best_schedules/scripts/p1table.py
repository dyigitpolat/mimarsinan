""
import json, sys, glob, hashlib
from p1jobs import *
P = {}
for f in glob.glob(sys.argv[2] + "/*.json"): r = json.load(open(f)); P[r["id"]] = r
def pid(N, k, row="shared"): return f"{arch}_N{N}_" + hashlib.sha256(json.dumps([arch, N, k, row], sort_keys=True).encode()).hexdigest()[:10]
def priced(x, N, K, row="shared"):
    ""
    p = P.get(pid(N, x["keys"], row)) if x and "keys" in x else None; c = p and p.get("k", {}).get(str(K))
    if c and c.get("time_us"): return dict(time=c["time_us"], energy=c["energy_uJ"], area=c["area_mm2"], passes=c["passes"], barriers=c["barriers"], loads=c["writing"], B=x["B"], D=x["D"], groups=len(x["groups"]), stay=len(x["stay"]), once=x["once"], cores=N, plan=pid(N, x["keys"], row), priced=True, model_time=x["t"], model_energy=x["e"])
    if p and p.get("refusal"): return dict(refused=str(p["refusal"])[:200], cores=N)
    return x and dict(time=float(x["t"]), energy=float(x["e"]), area=.34 + .1154 * N + .0826 * -(-N // 4), passes=float(x["passes"]), barriers=float(x["barriers"]), loads=x.get("loads", len(x["groups"])), B=x.get("B"), D=x.get("D"), groups=len(x["groups"]), cores=N, priced=False)
F = dict(time=lambda r: r["time"], energy=lambda r: r["energy"], edp=lambda r: r["time"] * r["energy"], adp=lambda r: r["time"] * r["area"])
def unrolled(N, K):
    i = pid(N, {}, "unrolled"); p = P.get(i); c = p and p["k"].get(str(K))
    if not c: return None, None
    s = dict(time=c["time_us"], energy=c["energy_uJ"], area=c["area_mm2"], passes=c["passes"], barriers=c["barriers"], loads=c["writing"], cores=N, priced=True, plan=i); w = c["watts"]; nb = c["writing"] / K; t = s["time"] - (s["barriers"] - nb) * .465
    return s, {**s, "time": t, "energy": s["energy"] - (s["barriers"] - nb) * .989e-3 - w * (s["time"] - t), "barriers": nb, "priced": False, "bound": True}
if __name__ == "__main__":
    out = {}; OWN = {r["N"]: r for r in json.load(open(sys.argv[5]))["rows"]} if len(sys.argv) > 5 else R
    for K in map(int, sys.argv[3].split(",")):
        q = lambda N, side, key: (lambda v: v if isinstance(v, list) else [v] if v else [])((R[N]["K"][str(K)].get(side) or {}).get(key))
        def cell(side, key, m, N): c = [r for x in q(N, side, key) if (r := priced(x, N, K)) and "refused" not in r]; return min(c, key=lambda r: (F[m](r), r["time"])) if c else None
        for m in F:
            key = "time" if m == "adp" else m; near = [N for _v, N, _x in best("ours|ext", m, K)[:3]]; o = min((c for N in near if (c := cell("ours|ext", key, m, N))), key=lambda r: F[m](r))
            for view, N in (("best core count", o["cores"]), ("242 cores", 242)):
                row = {"MimarSinan": cell("ours|ext", key, m, N)}; ref = F[m](row["MimarSinan"])
                for nm, s in (("published, pipeline of products (S1)", "exact partition|lit"), ("published, pipeline of samples (S2)", "S2"), ("COMPASS's search, S1", "compass|lit"), ("greedy partition, S1", "greedy|lit"), ("greedy partition, S2", "S2 greedy"), ("one copy, layer by layer, S1", "layer|lit"), ("one copy, layer by layer, S2", "S2 layer"), ("MimarSinan with COMPASS's search", "compass|ext"), ("MimarSinan with the greedy partition", "greedy|ext"), ("MimarSinan, one copy, layer by layer", "layer|ext"), ("MimarSinan, no layer stays", "ours, no layer stays|ext"), ("COMPASS's search, toolchain before", "compass|old")): row[nm] = cell(s, key, m, N)
                u, ub = unrolled(N, K); row["unrolled"], row["unrolled, one barrier per load"] = u, ub; row = {k: v for k, v in row.items() if v}
                own = {}
                for nm, s in (("published, pipeline of products (S1)", "exact partition|lit"), ("published, pipeline of samples (S2)", "S2")):
                    o_ = sorted((m2[m](x, r["area"]), n, x) for n, r in OWN.items() if (x := (lambda v: v[0] if isinstance(v, list) and v else v)((r["K"][str(K)].get(s) or {}).get(key))))
                    own[nm] = min((c for _v, n, x in o_[:3] if (c := priced(x, n, K)) and "refused" not in c), key=lambda r: F[m](r))
                out[f"batch {K}|{m}|{view}"] = dict(value=ref, rows=row, ratio={k: F[m](v) / ref for k, v in row.items()}, own_chip=own, own_ratio={k: F[m](v) / ref for k, v in own.items()})
        N = min(R); out[f"batch {K}|area|least core count"] = {k: {s: cell(s, k, k, N) for s in SIDES + S2_} for k in ("time", "energy")} | dict(unrolled=unrolled(N, K))
    json.dump(out, open(sys.argv[4], "w"), indent=0)
    for k, v in out.items():
        if "rows" not in v: print(k, {a: {s: (round(x["time"], 1), round(x["energy"], 1), x["priced"]) for s, x in b.items() if x} for a, b in v.items() if a != "unrolled"}); continue
        print("==", k, round(v["value"], 1))
        for n, r in v["rows"].items(): print(f"   {n:40s} {v['ratio'][n]:7.2f}x  t {r['time']:8.1f} e {r['energy']:7.1f} N {r['cores']} A {r['area']:.1f} P {r['passes']:.0f} bar {r['barriers']:.0f} loads {r['loads']} B{r.get('B')} D{r.get('D')} {'' if r['priced'] else 'ESTIMATE'} {'stay ' + str(r['stay']) if r.get('stay') else ''}")
        print("   own chip:", {n: (round(v["own_ratio"][n], 2), r["cores"], round(r["time"], 1), round(r["energy"], 1), r["priced"]) for n, r in v["own_chip"].items()})
