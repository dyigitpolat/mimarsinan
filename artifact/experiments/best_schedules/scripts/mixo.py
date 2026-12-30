""
from over import *
N = int(sys.argv[1]); n = net("R18-w100", N); tab = pickle.load(open(PB_ / "out/ov/rows_R18-w100.pkl", "rb"))[n.digest]; K = 64; s2(n, N, K, mus=(0.0,)); T = [d for d in s2.__defaults__ if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict)][0]; T = next(iter(T.values())); best = (1e9,)
for B in BS:
    U = {}
    for ab in set(tab) | set(T):
        c = []
        if (x := tab.get(ab, {}).get((B, 1))) is not None:
            r = x[0]; m = (r[:, FX["tiles"]] <= N) & (r[:, FX["pk1"]] <= LIM); r = r[m]
            if len(r): c.append((float((r[:, FX["base1"]] / B + r[:, FX["E"]] / B * TB + np.maximum(0, r[:, FX["W"]] / K * WR - r[:, FX["slack1"]] / B)).min()), "S1"))
        if ab in T: c.append((min(q[4] * TB + max(q[3] * TC, q[6] * TS + q[5] / K * W0) for q in T[ab]), "S2"))
        if c: U[ab] = min(c)
    r = dp(U, n.nl); best = min(best, (r[0] + n.rest(N) - TB / B, B, [(a, b, U[a, b][1]) for a, b in r[1]]))
print(TB * 1e3, N, round(float(best[0]), 1), best[1:], flush=True)
