""
import json, collections
from pathlib import Path
T = Path(__file__).resolve().parent.parent
MAIN = {"study": ("one", "none"), "gen": ("own", "host")}
def points(K=64):
    L = json.loads((T / "out/distinct.json").read_text()); R = {r["id"]: r for r in json.loads((T / "out/requests.json").read_text())}; plan = {i: q["plan"] for q in L for i in q["requests"]}; out = []
    for i, r in R.items():
        p = json.loads((T / f"out/price/{i}.json").read_text())
        for x in p.get("prices", []):
            if x["K"] == K: out.append(dict(plan=plan[i], request=i, digest=p["digest"], chip=x["chip"], store=x["store"], cores=r["N"], geometry=f"{r['axons']}x{r['neurons']}", passes=p["passes"], no_price=x.get("refusal") or x.get("refused") or None, core_area_mm2=None if not x.get("area_mm2") else x["area_mm2"][1] - (x.get("fixed_mm2") or [0, 0, 0])[1], time_us=x.get("t_us") and x["t_us"][1], energy_uJ=x.get("e_uJ") and x["e_uJ"][1]))
    return out
def front(P, axes=("core_area_mm2", "time_us", "energy_uJ")):
    P = [p for p in P if all(p[a] is not None for a in axes)]; v = [tuple(round(p[a], 9) for a in axes) for p in P]
    return [p for p, x in zip(P, v) if not any(all(a <= b for a, b in zip(y, x)) and y != x for y in v)]
if __name__ == "__main__":
    A = points(); C = collections.defaultdict(list)
    for p in A: C[p["chip"]].append(p)
    union = set()
    for c, P in C.items():
        m = [p for p in P if p["store"] in MAIN["gen" if c.startswith("generic") else "study"]]; print(c, collections.Counter(p["store"] for p in P), "unpriced", sum(p["core_area_mm2"] is None or p["time_us"] is None or p["energy_uJ"] is None for p in P))
        for name, Q in (("main store", m), ("every store", P)):
            F = front(Q); s = sorted({p["plan"] for p in F}); print("  ", name, len(Q), "points,", len({p["plan"] for p in Q}), "plans; front:", len(F), "points", len(s), "plans", s)
            if name == "main store": union |= set(s)
    print("plans on a front:", len(union), sorted(union))
