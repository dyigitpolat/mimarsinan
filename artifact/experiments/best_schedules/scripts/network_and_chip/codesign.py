""
import json, sys, glob, os; from pathlib import Path
PB = Path("records/refinement/best_schedules"); ACC = json.load(open("records/refinement/barrier_elimination/out/accuracy.json")); LE = json.load(open(PB / "out/least.json")); NET = list(ACC); D = {a: json.load(open(PB / f"out/cd/{a}.json")) for a in NET if (PB / f"out/cd/{a}.json").exists()}; PR = {}
import hashlib
def pid(a, N, k): return f"{a}_N{N}_" + hashlib.sha256(json.dumps([a, N, k, "shared"], sort_keys=True).encode()).hexdigest()[:10]
for f in glob.glob(str(PB / "out/cd/price/*.json")): r = json.load(open(f)); PR[r["id"]] = r
M = dict(time=lambda r: r[0], energy=lambda r: r[1], area=lambda r: r[2], edp=lambda r: r[0] * r[1]); jobs = {}
def cand(a, K, cap, side="ours|ext"):
    ""
    o = []
    for r in D[a]["rows"]:
        if r["N"] > cap or not r["K"].get(str(K)): continue
        for key, L in (r["K"][str(K)].get(side) or {}).items():
            for x in L[:1]:
                i = pid(a, r["N"], x["keys"]); p = PR.get(i, {}).get("k", {}).get(str(K)); jobs.setdefault(i, dict(id=i, arch=a, N=r["N"], keys=x["keys"], ks=[K])); jobs[i]["ks"] = sorted(set(jobs[i]["ks"]) | {K}); o.append((p["time_us"], p["energy_uJ"], p["area_mm2"], r["N"], i, True) if p and p.get("time_us") else (x["t"], x["e"], r["area"], r["N"], i, False))
    return o
def best(a, K, cap, m, only=None, side="ours|ext"):
    c = [x for x in cand(a, K, cap, side) if only is None or x[3] == only]; return min(c, key=lambda x: (M[m](x), x[2], M["time"](x))) if c else None
if __name__ == "__main__":
    W = {a: LE[a]["weights"] for a in NET}; H = {a: LE[a]["holds_all"] for a in NET}; out = {}; need = set()
    MAC = {}
    for a in NET:
        import pickle; dg = json.load(open(PB / f"out/struct/{a}.json"))["242"]; sys.path.insert(0, "/work/worktrees/tcad-refine/src"); MAC[a] = pickle.load(open(PB / f"out/struct/{a}_{dg}.pkl", "rb"))["macs"]
    ALL = {}
    for K, cap, m, who in [(K, cap, m, who) for K in (64, 16, 1) for cap in (242, 740) for m in M for who in ("19 networks", "11 of the pool", "19 networks, size in multiply-accumulates")]:
                if (K, cap, m) not in ALL: ALL[K, cap, m] = {a: best(a, K, cap, m) for a in D}
                size = MAC if "multiply" in who else W; B = {a: x for a, x in ALL[K, cap, m].items() if x and ("-s" not in a and "-k" not in a or "19" in who)}; T = sorted({ACC[a] for a in B}); order = sorted(B, key=lambda a: (size[a], -ACC[a])); picks = []; topa = -1
                for a in order:
                    if ACC[a] > topa: picks.append(a); topa = ACC[a]
                ref = best("R18-w100", K, cap, m); rows = []
                for t in T:
                    ok = [a for a in B if ACC[a] >= t]; co = min(ok, key=lambda a: (M[m](B[a]), -ACC[a])); f = lambda a, x: x and dict(network=a, accuracy=ACC[a], cores=x[3], time=x[0], energy=x[1], area=x[2], value=M[m](x), over_codesign=M[m](x) / M[m](B[co]), plan=x[4], priced=x[5]); big = max(ok, key=lambda a: W[a]); fits = [a for a in ok if H[a] <= 242]; bf = max(fits, key=lambda a: W[a]) if fits else None
                    c1 = next(a for a in order if ACC[a] >= t); c2 = min((a for a in picks if ACC[a] >= t), key=lambda a: M[m](B[a])); chip = {a: best(a, K, cap, m, only=ref[3]) for a in ok if K} if m != "area" else {}
                    chip = {a: x for a, x in chip.items() if x}; ch = min(chip, key=lambda a: M[m](chip[a])) if chip else None
                    rows.append(dict(target=t, codesign=f(co, B[co]), largest_on_242=f(big, best(big, K, 242, m, only=242)), largest_that_fits_242=bf and f(bf, best(bf, K, 242, m, only=242)), holds_all_weights=f(big, best(big, K, 10 ** 9, m, only=H[big], side="one load|ext")), network_first=f(c2, B[c2]), network_first_alone=f(c1, B[c1]), chip_first=ch and f(ch, chip[ch])))
                out[f"batch {K}|cap {cap}|{m}|{who}"] = rows
                for r in rows:
                    for x in r.values():
                        if isinstance(x, dict): need.add(x["plan"])
    (PB / "out/cd_result.json").write_text(json.dumps(out, indent=0)); J = [j for i, j in jobs.items() if i in need and i not in PR]; (PB / "out/cd_jobs.json").write_text(json.dumps(J)); print(len(need), "plans in the result,", len(J), "to price")
    for k, rows in out.items():
        s = lambda n: [r[n]["over_codesign"] for r in rows if r[n]]; g = lambda v: f"{sum(x > 1.001 for x in v)}/{len(v)} max {max(v):.2f} median {sorted(v)[len(v) // 2]:.2f}" if v else "-"
        print(k, "| network first", g(s("network_first")), "| alone", g(s("network_first_alone")), "| chip first", g(s("chip_first")), "| largest on 242", g(s("largest_on_242")), "| largest that fits", g(s("largest_that_fits_242")), "| holds all", g(s("holds_all_weights")))
