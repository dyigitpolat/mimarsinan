""
import plan as P, shape as S, pack
LIM = P.LIM
def bestD(d, ch, c, B):
    ""
    ok = lambda D: P.peak(ch, P.run(d, P.pools(ch), c, D, B)[2]) <= LIM
    if not ok(1): return None
    lo, hi = 1, 65
    while hi - lo > 1:
        m = (lo + hi) // 2
        if ok(m): lo = m
        else: hi = m
    r = [(P.time_of(d, ch, c, D, B)[0], D) for D in range(max(1, lo - 4), min(64, lo + 2) + 1) if D <= lo or ok(D)]
    return min(r)
def fastest(d, ch, Bs=(16,), n=242, starts=3, wide=False):
    ""
    L = S.layers(d, ch); free = [i for i, l in enumerate(L) if l[5]]; one = (1,) * len(L)
    if not pack.fits(d, ch, one, n): return None
    fam = sorted({tuple(S.up(l[0], p) if l[5] else 1 for l in L) for p in range(1024, 15, -1)}, key=sum); fam = [c for c in fam if S.cores(d, ch, c) <= n + 14 and pack.fits(d, ch, c, n)] or [one]; best = None
    for B in Bs:
        memo = {}
        def cost(c):
            if c not in memo: r = bestD(d, ch, c, B); memo[c] = (r[0], c, r[1]) if r else (9e9, c, 0)
            return memo[c]
        for s in sorted(map(cost, fam))[:starts]:
            cur = s
            while True:
                c = cur[1]; mv = [c[:i] + (c[i] + 1,) + c[i + 1:] for i in free if c[i] < L[i][0]]; mv += [y[:j] + (y[j] - 1,) + y[j + 1:] for i, y in zip([i for i in free if c[i] < L[i][0]], list(mv)) for j in free if j != i and y[j] > 1] if wide else []
                nx = min((cost(y) for y in mv if pack.fits(d, ch, y, n)), default=cur)
                if nx[0] >= cur[0] - 1e-9: break
                cur = nx
            if cur[0] < 9e8 and (best is None or cur[0] < best[0] - 1e-9): best = (cur[0], B, cur[2], cur[1])
    return best
