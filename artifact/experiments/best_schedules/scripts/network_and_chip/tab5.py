""
import json
from pathlib import Path
PB = Path("records/refinement/best_schedules"); o = json.load(open(PB / "out/ov/final_cd.json")); A = lambda m, cap=242, K=64, w="19 networks": {r["target"]: r for r in o[f"batch {K}|at most {cap} cores|{m}|{w}"]}
T, E, D = A("time"), A("energy"), A("edp"); n = {"w025": "x1/4", "w035": "x1/(2 sqrt2)", "w050": "x1/2", "w071": "x1/sqrt2", "w100": "x1", "k097": "(k = 0.97)"}
def name(a): p, q = a.split("-"); return p + " " + (n.get(q) or "(" + q[1:].replace("_", ", ") + ")")
f = lambda x: f"{x['cores']}, {x['time']:.1f}, {x['energy']:.1f}" + ("" if x["priced"] else "*"); g = lambda q: f"{q['over']:.2f}" if q else "none fits"
for t in (65.24, 68.08, 69.66, 69.7, 71.02, 71.54, 74.36, 74.68):
    a, e = T[t]["codesign"], E[t]["codesign"]; print(f"| {t:.2f} | {name(a['network'])}, {f(a)} | {'the same' if a['network'] == e['network'] else name(e['network'])}, {f(e)} | {g(T[t]['largest_that_fits_242'])} | {T[t]['holds_all_weights']['over']:.1f} | {g(T[t]['network_first'])}, {g(E[t]['network_first'])} | same network in energy x time: {D[t]['codesign']['network'] == a['network']}")
c = [x["priced"] for k, R in o.items() for r in R for x in r.values() if isinstance(x, dict)]; print("entries", len(c), "without a price", c.count(False), "| table 242 unpriced:", [(m, t) for m, X in (("time", T), ("energy", E), ("edp", D)) for t, r in X.items() for k, x in r.items() if isinstance(x, dict) and not x["priced"]][:20])
for K in (64, 1):
    for cap in (242, 740):
        for m in ("time", "energy", "edp"):
            for w in ("11 of the pool", "19 networks", "19 networks, size in multiply-accumulates"):
                R = A(m, cap, K, w).values(); s = lambda k: (lambda v: f"{sum(x > 1.001 for x in v)}/{len(v)} {max(v):.2f} med {sorted(v)[len(v) // 2]:.2f}")([r[k]["over"] for r in R if r[k]]); print(K, cap, m, w[:28], "| rule", s("network_first"), "| chip first", s("chip_first"), "| fits", s("largest_that_fits_242"), "| largest on 242", s("largest_on_242"), "| holds all", s("holds_all_weights"))
