""
import sys
from over import *
arch, N, K, NW, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; n = net(arch, N); DO = tuple(d for d in DS if d > 1); BB = [b for b in srch_bs() if K % b == 0]; _f = {}
def fam(a, b):
    if (a, b) not in _f: _f[a, b] = family(n, a, b, N)
    return _f[a, b]
def ok(G, B, D, opt): return all(c is None or ((q := prof(n, a, b, c, D, B)) is not None and q[FX["pk1" if "T" in opt else "pk0"]] <= LIM and n.tiles(a, b, c) <= N) for a, b, c in G)
def climb(arg):
    G, B, D, opt, m, pub = arg; best = OPlan(n, N, K, B, D, G, opt); v0 = val(m, best.t, best.e); t0 = time.time(); seen = set(); out = [best]
    for _r in range(8):
        C = [(G, b_, D, opt) for b_ in BB if b_ != B] + ([] if pub else [(G, B, d, opt) for d in range(max(2, D - 6), D + 7) if d != D]) + [(G, B, D, o) for o in ("WT", "W", "T") if o != opt]
        for i, (a, b, c) in enumerate(G):
            if c is None: continue
            F = fam(a, b); at = int(np.argmin([abs(n.tiles(a, b, x) - n.tiles(a, b, c)) for x in F])); C += [(G[:i] + [(a, b, x)] + G[i + 1:], B, D, opt) for x in F[max(0, at - 3):at + 4]]
        for i in range(len(G) - 1):
            for d in (-2, -1, 1, 2):
                mid = G[i][1] + d; a, b = G[i][0], G[i + 1][1]
                if G[i][2] is None or G[i + 1][2] is None or not a < mid < b or n.tiles(a, mid, None) > N or n.tiles(mid, b, None) > N or n.seg[a] != n.seg[mid - 1] or n.seg[mid] != n.seg[b - 1]: continue
                near = lambda F, T: F[int(np.argmin([abs(max(x) - T) for x in F]))]; f1, f2 = fam(a, mid), fam(mid, b)
                C += [(G[:i] + [(a, mid, x), (mid, b, y)] + G[i + 2:], B, D, opt) for x in {near(f1, max(G[i][2])), f1[-1]} for y in {near(f2, max(G[i + 1][2])), f2[-1]}]
        got = None
        for g_, b_, d_, o_ in C:
            key = (tuple(g_), b_, d_, o_)
            if key in seen or (o_ != "W" and is_cut_at(n, N) and not pub) or not ok(g_, b_, d_, o_): continue
            seen.add(key); p = OPlan(n, N, K, b_, d_, g_, o_); v = val(m, p.t, p.e)
            if v < v0 * (1 - 1e-9): v0, got = v, (g_, b_, d_, o_, p)
        if got is None or time.time() - t0 > 900: break
        G, B, D, opt, best = got; G = list(G); out.append(best)
    return pub, best.rec()
def dp_job(arg):
    pub, wt = arg; return pub, [(p.groups, p.B, p.D, p.opt, p.rec()) for p in osearch(n, TAB, N, K, (1,) if pub else DO, top=20, wts=(wt,))]
def s2deep():
    ""
    s2(n, N, K, "any", mus=(0.0,)); T = [d for d in s2.__defaults__ if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict)][0]; T = T[n.arch, n.digest, N, K] if (n.arch, n.digest, N, K) in T else next(iter(T.values())); wt = watts(N); lane = n.rest(N); e0 = n.base_energy(); out = []; U = {ab: np.array([(r[4] * TB, max(r[3] * TC, r[6] * TS), r[5] / K * W0, max(0.0, r[3] * TC - r[6] * TS), r[1]) for r in rows], float) for ab, rows in T.items()}
    for mu in (0.0, .02, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .6, .7, .8, .9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 30.0, 100.0, 1e6):
        for lam in np.linspace(0, 1, 11):
            tt = {}
            for ab, u in U.items(): t = u[:, 0] + u[:, 1] + lam * (u[:, 2] - u[:, 3]); j = J(mu, t, u[:, 4] + wt * t); i = int(np.argmin(j)); tt[ab] = (float(j[i]), i)
            r = dp(tt, n.nl); G = [(a, b, tt[a, b][1]) for a, b in r[1]]; u = np.array([U[a, b][i] for a, b, i in G]); rows = [T[a, b][i] for a, b, i in G]; t = u[:, 0].sum() + u[:, 1].sum() + max(0.0, u[:, 2].sum() - u[:, 3].sum()) + lane; e = e0 + u[:, 4].sum() + wt * t
            out.append(dict(t=float(t), e=float(e), groups=[(a, b, x[2]) for (a, b, _i), x in zip(G, rows)], passes=float(sum(x[3] for x in rows)), barriers=float(sum(x[4] for x in rows)), kept_B=float(sum(x[6] for x in rows)), loads=len(G), opt="WT"))
    return out
if __name__ == "__main__":
    t0 = time.time(); TAB = pickle.load(open(PB_ / os.environ.get("ROWS", f"out/ov/rows_{arch}.pkl"), "rb"))[n.digest]; jobs = [(p, w) for p in (False, True) for w in WTS + ((1.0, .05), (1.0, .3), (1.0, .6), (1.0, 1.2), (1.0, 5.0))]; R = {False: [], True: []}
    with mp.Pool(NW) as P:
        for pub, r in P.imap_unordered(dp_job, jobs, chunksize=1): R[pub] += r
    b0 = {p: {m: min(val(m, x[4]["t"], x[4]["e"]) for x in R[p]) for m in METRICS} for p in R}; S = {}
    for p in R:
        for m in METRICS:
            for x in sorted(R[p], key=lambda x: val(m, x[4]["t"], x[4]["e"]))[:6]: S[p, m, json.dumps(x[4]["keys"], sort_keys=True)] = (list(x[0]), x[1], x[2], x[3], m, p)
    with mp.Pool(NW) as P: C = P.map(climb, list(S.values()), chunksize=1)
    best = lambda L_, k=6: {m: sorted({json.dumps([x["groups"], x["B"], x["D"], x["opt"]], default=str): x for x in L_}.values(), key=lambda x: val(m, x["t"], x["e"]))[:k] for m in METRICS}
    o = dict(ours=best([x[4] for x in R[False]] + [r for p, r in C if not p]), S1=best([x[4] for x in R[True]] + [r for p, r in C if p])); z = s2deep() + s2o(n, N, K); o["S2"] = {m: sorted({(round(x["t"], 9), round(x["e"], 9)): x for x in z}.values(), key=lambda x: val(m, x["t"], x["e"]))[:6] for m in METRICS}
    Path(OUT).parent.mkdir(parents=True, exist_ok=True); Path(OUT).write_text(json.dumps(dict(arch=arch, N=N, K=K, barrier_ns=TB * 1e3, sides=o), default=float)); print(arch, N, K, "ns", TB * 1e3, "before the local search", {("S1" if p else "ours"): {m: round(v, 3) for m, v in q.items()} for p, q in b0.items()}, "after", {s: {m: round(val(m, v[0]["t"], v[0]["e"]), 3) for m, v in q.items()} for s, q in o.items()}, round(time.time() - t0), "s", flush=True)
