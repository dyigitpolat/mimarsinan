""
import json, functools; from pathlib import Path
from collect14 import PB, BARS, NS, sources, pid14
area = lambda N: .34 + .1154 * N + .0826 * -(-N // 4); watts = lambda N, dram=True: (5 + .05 * N + .25 + (39 if dram else 0)) * 1e-3; ESYNC = .989e-3
@functools.lru_cache(None)
def _all(N, K):
    out = {}
    for kind, s, b, x in sources(N, K):
        k = (kind, s, json.dumps(x["keys"], sort_keys=True) if "keys" in x else (round(float(x["t"]) - float(x["barriers"]) * b * 1e-3, 6), round(float(x["barriers"]), 6)));  out.setdefault(k, (kind, s, b, x))
    return list(out.values())
@functools.lru_cache(None)
def price14(kind, i):
    f = PB / f"out/p14/{kind}/{i}.json"; return json.load(open(f)) if f.exists() else None
def recs(N, K, b, kinds=("plain", "ov")):
    R = {"ours": [], "S1": [], "S2": []}; miss = 0
    for kind, s, b0, x in _all(N, K):
        if kind not in kinds: continue
        d = b - b0; dram = not (bool(x.get("once")) if "once" in x else (x.get("loads") == 1 and not x.get("kept_B"))); bar = float(x["barriers"]); t = float(x["t"]) + bar * d * 1e-3
        r = dict(t=t, e=float(x["e"]) + watts(N, dram) * bar * d * 1e-3, N=N, area=area(N), B=x.get("B"), D=x.get("D"), opt=x.get("opt", ""), stay=len(x.get("stay") or []), once=bool(x.get("once")), groups=len(x["groups"]), passes=float(x["passes"]), barriers=bar, src="overlap" if kind == "ov" else "plain", priced=False, loads=x.get("loads"), found_at=b0)
        if s == "ours" or (s == "S1" and kind == "plain"):
            q = price14(kind, pid14(N, K, x["keys"])); v = q and q["bar"].get(str(b), {}).get(str(K))
            if v and v.get("time_us") and v.get("energy_uJ"): r.update(t=v["time_us"], e=v["energy_uJ"], priced=True, loads=v["writing"])
            elif s == "ours": miss += 1
            if s == "ours" and not r["priced"]: continue
        R[s].append(r)
    R["unpriced"] = miss; return R
def slope_test(P):
    ""
    s = [(P[i + 1][1] - P[i][1]) / (P[i + 1][0] - P[i][0]) for i in range(len(P) - 1)]; return max((b - a) / max(abs(a), 1e-12) for a, b in zip(s, s[1:])), s
if __name__ == "__main__":
    out = {}
    for kinds in (("plain", "ov"), ("plain",)):
        for N in (242, 740):
            for side in ("ours", "ours, no layer stays", "S1", "S2"):
                for m, f in (("time", lambda r: r["t"]), ("energy", lambda r: r["e"])):
                    P = []
                    for b in BARS: q = recs(N, 64, b, kinds); L = q["ours" if side.startswith("ours") else side]; L = [r for r in L if not r["stay"]] if "no layer" in side else L; P.append((b, min(map(f, L))))
                    w, s = slope_test(P); out[f"{'with' if len(kinds) == 2 else 'without'} overlap|{N}|{side}|{m}"] = dict(points=P, largest_relative_increase_of_the_slope=w, passed=w <= 1e-6); print("with" if len(kinds) == 2 else "without", N, side, m, "ok" if w <= 1e-6 else f"FAILS {w:.2g}", [round(x[1], 2) for x in P])
    json.dump(out, open(PB / "out/p14/curves.json", "w"), indent=0); print("unpriced plans of ours", {N: recs(N, 64, 465)["unpriced"] for N in (242, 740)})
