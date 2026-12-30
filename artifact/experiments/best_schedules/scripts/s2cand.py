""
import sys
from over import *
def cands(n, N, K):
    s2(n, N, K, "any", mus=(0.0,)); T = [d for d in s2.__defaults__ if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict)][0]; T = T[n.arch, n.digest, N, K] if (n.arch, n.digest, N, K) in T else next(iter(T.values())); wt = watts(N); lane = n.rest(N); e0 = n.base_energy(); U = {ab: np.array([(r[4] * TB, max(r[3] * TC, r[6] * TS), r[5] / K * W0, max(0.0, r[3] * TC - r[6] * TS), r[1], 0.0 if r[2] is None else r[7] / N) for r in rows], float) for ab, rows in T.items()}; S = {}
    for mu in (0.0, .1, .3, .6, 1.0, 2.0):
        for lam in np.linspace(0, 1, 26):
            for pen in (0.0, .15, .3, .5, .75, 1.0, 1.1, 1.25, 1.4, 1.55, 1.7, 1.85, 2.0):
                tt = {}
                for ab, u in U.items(): free = (1 - u[:, 5]) * pen if pen <= 1 else pen - 1; t = u[:, 0] + u[:, 1] + lam * (u[:, 2] - free * u[:, 3]); j = J(mu, t, u[:, 4] + wt * t); i = int(np.argmin(j)); tt[ab] = (float(j[i]), i)
                r = dp(tt, n.nl); S[tuple((a, b, tt[a, b][1]) for a, b in r[1])] = 1
    out = []
    for G in S:
        u = np.array([U[a, b][i] for a, b, i in G]); rows = [T[a, b][i] for a, b, i in G]; t = u[:, 0].sum() + u[:, 1].sum() + max(0.0, u[:, 2].sum() - u[:, 3].sum()) + lane
        out.append(dict(t=float(t), e=float(e0 + u[:, 4].sum() + wt * t), groups=[(a, b, x[2]) for (a, b, _i), x in zip(G, rows)], passes=float(sum(x[3] for x in rows)), barriers=float(sum(x[4] for x in rows)), kept_B=float(sum(x[6] for x in rows)), loads=len(G), opt="WT"))
    return out
D = Path(sys.argv[3]); D.mkdir(parents=True, exist_ok=True)
for N in map(int, sys.argv[1].split(",")):
    for K in map(int, sys.argv[2].split(",")):
        f = D / f"R18-w100_{N}_{K}_{int(round(TB * 1e3))}.json"
        if f.exists(): continue
        R = cands(net("R18-w100", N), N, K); q = {m: sorted(R, key=lambda x: val(m, x["t"], x["e"]))[:4] for m in METRICS}; f.write_text(json.dumps(q)); print(N, K, "ns", round(TB * 1e3), {m: (round(v[0]["t"], 2), round(v[0]["e"], 1)) for m, v in q.items()}, len(R), flush=True)
