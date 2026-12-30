""
import sys; sys.argv = [sys.argv[0], "none"]
from ovfinal import *
import pickle
ACC = J("../barrier_elimination/out/accuracy.json"); LE = J("out/least.json"); NET = [a for a in ACC if (PB / f"out/ov/cd/{a}.json").exists()]; W = {a: LE[a]["weights"] for a in NET}; H = {a: LE[a]["holds_all"] for a in NET}; M = {"time": "strict", "energy": "energy", "area": "area", "edp": "edp"}; V = dict(val, area=lambda r: r["area"]); sys.path.insert(0, "records/refinement/concurrent_writes/tree_record/src"); MAC = {a: pickle.load(open(PB / f"out/struct/{a}_{json.load(open(PB / f'out/struct/{a}.json'))['242']}.pkl", "rb"))["macs"] for a in NET}
D = {}; KEYS = {}
for a in NET:
    o = {r["N"]: r["K"] for r in J(f"out/ov/cd/{a}.json")["rows"]}; p = {r["N"]: r["K"] for r in J(f"out/cd/{a}.json")["rows"]}
    for N in set(o) | set(p):
        for K in ("64", "1"):
            R = []
            for x in lst(o.get(N, {}).get(K, {}).get("ours")): R.append(dict(rec(a, N, int(K), x, "overlap"), arch=a, keys=x["keys"], K=int(K)))
            for s in ("ours|ext", "one load|ext"):
                for m, L_ in (p.get(N, {}).get(K, {}).get(s) or {}).items(): R += [dict(rec(a, N, int(K), x, "plain"), arch=a, keys=x["keys"], K=int(K)) for x in L_[:1]]
            D.setdefault((a, K), []).extend(R)
for a in NET:
    D.setdefault((a, "64"), []).extend(dict(r, arch=a, keys=None, K=64) for r in (deepn(a, 465) if a != "R18-w100" else []))
import cross14
for N_ in cross14.NS:
    for K_ in ("64", "1"): D.setdefault(("R18-w100", K_), []).extend(dict(r, arch="R18-w100", keys=None, K=int(K_)) for r in cross14.recs(N_, int(K_), 465)["ours"] if r["priced"])
def best(a, K, cap, m, only=None, once=False):
    c = [r for r in D[a, K] if r["N"] <= cap and (only is None or r["N"] == only) and (not once or r["once"])]; key = lambda r: (V[M[m]](r), r["area"], r["t"])
    if not c: return None
    b, q = min(c, key=key), min((r for r in c if r["priced"]), key=key, default=None); return q if q and V[M[m]](q) <= 1.01 * V[M[m]](b) else b
out = {}; need = {}
for K in ("64", "1"):
    for cap in (242, 740):
        for m in M:
            B0 = {a: best(a, K, cap, m) for a in NET}
            for who in ("19 networks", "11 of the pool", "19 networks, size in multiply-accumulates"):
                size = MAC if "multiply" in who else W; B = {a: r for a, r in B0.items() if r and ("19" in who or "-w" in a)}; order = sorted(B, key=lambda a: (size[a], -ACC[a])); picks, top = [], -1
                for a in order:
                    if ACC[a] > top: picks.append(a); top = ACC[a]
                ref = best("R18-w100", K, cap, m); rows = []
                for t in sorted({ACC[a] for a in B}):
                    ok = [a for a in B if ACC[a] >= t]; co = min(ok, key=lambda a: (V[M[m]](B[a]), -ACC[a])); v0 = V[M[m]](B[co]); f = lambda r: r and dict(network=r["arch"], accuracy=ACC[r["arch"]], cores=r["N"], time=r["t"], energy=r["e"], area=r["area"], over=V[M[m]](r) / v0, src=r["src"], opt=r["opt"], stay=r["stay"], once=r["once"], priced=r["priced"]); big = max(ok, key=lambda a: W[a]); fit = [a for a in ok if H[a] <= 242]; bf = max(fit, key=lambda a: W[a]) if fit else None; ch = [r for a in ok if (r := best(a, K, cap, m, only=ref["N"]))]
                    q = dict(codesign=B[co], largest_on_242=best(big, K, 242, m, only=242), largest_that_fits_242=bf and best(bf, K, 242, m, only=242), holds_all_weights=best(big, K, 10 ** 9, m, only=H[big], once=True), network_first=B[min((a for a in picks if ACC[a] >= t), key=lambda a: V[M[m]](B[a]))], network_first_alone=B[next(a for a in order if ACC[a] >= t)], chip_first=min(ch, key=V[M[m]]) if ch and m != "area" else None); rows.append(dict(target=t, **{k: f(r) for k, r in q.items()}))
                    if who == "19 networks":
                        for r in q.values():
                            if r and not r["priced"]: i = f"{r['arch']}_N{r['N']}_b465_" + h([r["arch"], r["N"], r["keys"], 465]); j = need.setdefault(i, dict(id=i, arch=r["arch"], N=r["N"], keys=r["keys"], ks=[], bar=465)); j["ks"] = sorted(set(j["ks"]) | {int(K)})
                out[f"batch {K}|at most {cap} cores|{m}|{who}"] = rows
(PB / "out/ov/final_cd.json").write_text(json.dumps(out, indent=0)); (PB / "out/ov/jobs_cd.json").write_text(json.dumps(list(need.values()))); print(len(NET), "networks,", len(need), "plans to price")
for k, rows in out.items():
    g = lambda n: (lambda v: f"{sum(x > 1.001 for x in v)}/{len(v)} max {max(v):.2f} median {sorted(v)[len(v) // 2]:.2f}" if v else "-")([r[n]["over"] for r in rows if r[n]]); print(k, "| network first", g("network_first"), "| alone", g("network_first_alone"), "| chip first", g("chip_first"), "| largest on 242", g("largest_on_242"), "| largest that fits", g("largest_that_fits_242"), "| holds all", g("holds_all_weights"))
