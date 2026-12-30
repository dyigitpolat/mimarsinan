""
import select2
from select2 import *
PO = merged(sys.argv[1]); K = 64; out = {}
for N in map(int, sys.argv[2].split(",")):
    n = net("R18-w100", N); pool = PO[n.digest]; s2(n, N, K); T2 = list(s2.__defaults__[3].values())[0]; best = {}
    for mu, m in ((0.0, "time"), (1e6, "energy")):
        for B in BS:
            t1 = table(n, pool, N, B, 1, K, mu, rule=True); wt = watts(N); t = {}
            for ab in set(t1) | set(T2):
                c = ([(t1[ab][0], "S1")] if ab in t1 else []) + ([(min(J(mu, r[0], r[1] + wt * r[0]) for r in T2[ab]), "S2")] if ab in T2 else []); t[ab] = min(c)
            r = dp(t, n.nl); const = n.lane_us(N) + LINK; v = r[0] + (const if mu == 0 else n.base_energy() + wt * const); best[m] = min(best.get(m, (1e9,)), (v, B, [(a, b, t[a, b][1]) for a, b in r[1]]))
    out[N] = best; print(TB * 1e3, "ns, cores", N, {m: (round(float(v[0]), 1), "B", v[1], v[2]) for m, v in best.items()}, flush=True)
