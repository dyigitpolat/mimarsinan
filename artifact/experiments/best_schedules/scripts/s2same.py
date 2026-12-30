""
import sys
from over import *
def stages(n, a, b, c, merge):
    g = n.group(a, b); ps = [0] * (b - a); at = {i: n.lv[i] - a for i in g["m"]}
    for x, js in enumerate(g["keys_of"]): l = at[g["tpl"][js[0]]]; ps[l] = max(ps[l], -(-int(g["ln"][x]) // c[x]))
    C = max(ps); st, cur = [], 0
    for l, p in enumerate(ps):
        if l and not (merge and cur + p <= C): st.append(st[-1] + 1); cur = p
        else: st.append(st[-1] if l else 0); cur += p
    return C, st
def same_rule(n, N, K, G):
    ""
    L_ = []; info = []
    for a, b, c, C, S, br, kept in G:
        for merge in (False, True):
            C_, st = stages(n, a, b, c, merge)
            if st[-1] + 1 == S: break
        assert C_ == C and st[-1] + 1 == S; E = K + S - 1; mv = int(round(kept * K / E)); g = n.group(a, b); lev = [st[n.lv[g["tpl"][j]] - a] for x in range(len(g["lk"])) for j in [x]]; own = [s for s, r in zip(lev, [c[x] for x in g["lk"]]) for _ in range(r)]
        tiles = tuple(Tile(round(z), min(own[i] for i in ks), max(own[i] for i in ks) + K - 1) for ks, z in cores_of(n, a, b, c)); L_.append(Load(tuple(Interval(C, mv, 0) for _ in range(E)), tiles)); info.append((C, br, mv, E))
    W_ = plan_overlap(L_, OverlapBudget(WBY, TBY, 1, N, 32, 4, 4, LIM))[1]; at = {}; t = 0.0
    for w in W_:
        if w.beside: at[w.at_load, w.interval] = at.get((w.at_load, w.interval), 0) + w.size
        else: t += w.size * WR
    for i, (C, br, mv, E) in enumerate(info):
        t += E * br * TB + mv * TS
        for e in range(E): t += max(C * TC, (mv if e + 1 < E else 0) * TS + at.get((i, e), 0) * WR)
    return t / K + n.rest(N)
def search(n, N, K):
    s2(n, N, K, "any", mus=(0.0,)); T = [d for d in s2.__defaults__ if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict)][0]; T = T[n.arch, n.digest, N, K] if (n.arch, n.digest, N, K) in T else next(iter(T.values())); lane = n.rest(N); U = {ab: np.array([(r[4] * TB, max(r[3] * TC, r[6] * TS), r[5] / K * W0, max(0.0, r[3] * TC - r[6] * TS)) for r in rows], float) for ab, rows in T.items()}; cand = {}
    for lam in np.linspace(0, 1, 26):
        for pen in (0.0, .15, .3, .5, .75, 1.0, 1.1, 1.25, 1.4, 1.55, 1.7, 1.85, 2.0):
            tt = {}
            for ab, u in U.items(): cores = np.array([0.0 if r[2] is None else r[7] if len(r) > 7 else 0.0 for r in T[ab]]) / N; free = (1 - cores) * pen if pen <= 1 else pen - 1; j = u[:, 0] + u[:, 1] + lam * (u[:, 2] - free * u[:, 3]); i = int(np.argmin(j)); tt[ab] = (float(j[i]), i)
            r = dp(tt, n.nl); G = tuple((a, b, tt[a, b][1]) for a, b in r[1]); u = np.array([U[a, b][i] for a, b, i in G]); cand[G] = u[:, 0].sum() + u[:, 1].sum() + max(0.0, u[:, 2].sum() - u[:, 3].sum()) + lane
    best = []
    for G, low in sorted(cand.items(), key=lambda x: x[1]):
        P = []
        for a, b, i in G:
            r = T[a, b][i]
            if r[2] is None: P = None; break
            C, br, S, items, cross = next(x for x in s2_group(n, N, a, b, r[2]) if abs((K + x[2] - 1) / K * x[0] - r[3]) < 1e-9 and abs((K + x[2] - 1) / K * x[1] - r[4]) < 1e-9); P.append((a, b, r[2], C, S, br, r[6]))
        if P: best.append((same_rule(n, N, K, P), float(low), [(a, b, c) for a, b, c, *_ in P]))
    def full(P):
        out = []
        for a, b, i in P:
            r = T[a, b][i]; C, br, S, _it, _cr = next(x for x in s2_group(n, N, a, b, r[2]) if abs((K + x[2] - 1) / K * x[0] - r[3]) < 1e-9 and abs((K + x[2] - 1) / K * x[1] - r[4]) < 1e-9); out.append((a, b, r[2], C, S, br, r[6]))
        return out
    idx = {}
    for G in cand:
        if all(T[a, b][i][2] is not None for a, b, i in G): idx[tuple((a, b, T[a, b][i][2]) for a, b, i in G)] = G
    top_ = sorted(best, key=lambda x: x[0])[:4]; t0 = time.time()
    for v0, low, g0 in top_:
        G = list(idx[tuple(g0)]); v = v0
        for _r in range(4):
            got = None; C_ = []
            for x, (a, b, i) in enumerate(G):
                u = U[a, b][:, 0] + U[a, b][:, 1] + .5 * U[a, b][:, 2]; C_ += [G[:x] + [(a, b, int(z))] + G[x + 1:] for z in np.argsort(u)[:24] if z != i]
            for x in range(len(G) - 1):
                for d in (-1, 1):
                    m = G[x][1] + d; a, b = G[x][0], G[x + 1][1]
                    if (a, m) in U and (m, b) in U and a < m < b:
                        f_ = lambda ab: np.argsort(U[ab][:, 0] + U[ab][:, 1] + .5 * U[ab][:, 2])[:4]; C_ += [G[:x] + [(a, m, int(p)), (m, b, int(q))] + G[x + 2:] for p in f_((a, m)) for q in f_((m, b))]
            for g in C_:
                if any(T[a, b][i][2] is None for a, b, i in g): continue
                w = same_rule(n, N, K, full(g))
                if w < v * (1 - 1e-9): v, got = w, g
            if got is None or time.time() - t0 > 900: break
            G = got; best.append((v, float("nan"), [(a, b, T[a, b][i][2]) for a, b, i in G]))
    return min(best, key=lambda x: x[0]), min(cand.values())
if __name__ == "__main__":
    N, K = int(sys.argv[1]), int(sys.argv[2]); n = net("R18-w100", N); (t, low, G), decl = search(n, N, K); Path(sys.argv[3]).write_text(json.dumps(dict(N=N, K=K, barrier_ns=TB * 1e3, buffer_B=LIM, time_us=t, declared_estimate_of_that_plan=low, least_declared_estimate=decl, groups=G), default=float)); print("buffer", LIM // 1024, "KB, barrier", TB * 1e3, "ns: same rule", round(t, 3), "declared for that plan", round(low, 3), "least declared", round(decl, 3), "loads", len(G), flush=True)
