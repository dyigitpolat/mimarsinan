import shape as S, plan as P, time
def tuples(d, slack=12):
    out = []
    for a in range(8, 400, 8):
        if S.cores(d, (a, a, a, a)) > 242 + slack: break
        for b in range(a, 2 * a + 1, 8):
            if S.cores(d, (a, b, b, b)) > 242 + slack: break
            for c in range(b, 2 * b + 1, 8):
                if S.cores(d, (a, b, c, c)) > 242 + slack: break
                for e in range(c, 2 * c + 1, 8):
                    if S.cores(d, (a, b, c, e)) > 242 + slack: break
                    out.append((a, b, c, e))
    return out
def bound(d, ch, budget=254):
    ""
    L = S.layers(d, ch); t = [S.tiles(l) for l in L]; best = None
    for p in range(16, 1025):
        if sum(x * (S.up(l[0], p) if l[5] else 1) for x, l in zip(t, L)) <= budget and max(l[0] for l in L if not l[5]) <= p: return p * P.TC + P.lane(d, ch) + P.LINK, p
if __name__ == "__main__":
    for d in ("R10", "R18", "R34"):
        T = tuples(d); fit = [c for c in T if S.cores(d, c) <= 242]; B = {c: bound(d, c) for c in T}; print(d, "tuples", len(T), "by sum of layers", len(fit), "c1 max", max(c[0] for c in T))
        for lim in (45, 58.4, 70, 85, 100, 1e9):
            ok = [c for c in T if B[c][0] <= lim]; ok.sort(key=lambda c: -S.weights(d, c)); print("  bound <=", lim, len(ok), [(c, round(S.weights(d, c) / 1e6, 2), round(S.macs(d, c) / 1e6), S.cores(d, c), round(B[c][0], 1)) for c in ok[:4]])
            ok.sort(key=lambda c: -S.weights(d, c) * S.macs(d, c)); print("      product", [(c, round(S.weights(d, c) / 1e6, 2), round(S.macs(d, c) / 1e6), S.cores(d, c), round(B[c][0], 1)) for c in ok[:3]])
