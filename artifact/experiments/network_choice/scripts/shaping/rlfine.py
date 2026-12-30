""
import sys, json, pickle, time, multiprocessing as mp, numpy as np, shape as S, plan as P, rl, rlnear; from rleval import Eval
from mimarsinan.mapping.support.resident_copies import _tiles
from mimarsinan.mapping.support.pipelined_multiplexing import layout_specs
import pack
EV = {}
def fine(a):
    d, ch = a; t0 = time.time(); ev = EV[d]; L = S.layers(d, ch); np_ = P.pools(ch); top = ev.top; g = rl.graph(d, np_); tl = [S.tiles(l) for l in L]; cells = [(l[1] - l[2]) * l[3] for l in L]; wd = np.array([*ch, 16]); sp = pack.specs(d, ch); base = P.lane(d, ch) + P.LINK; first = ev(ch, full=True); BD = {(B, dd) for t, B, D, _s in first for dd in (D - 1, D, D + 1) if dd > 0}
    memo, tm = {}, {}; best = (first[0][0], None)
    def fits(ks, c):
        s = sum(tl[k] * x for k, x in zip(ks, c))
        if s <= 242: return True
        if s > 250: return False
        k = (ks[0], c)
        if k not in tm: x = _tiles(layout_specs(sp, list(ks), c), pack.CT, True, True); tm[k] = x is not None and x <= 242
        return tm[k]
    for B, D in sorted(BD):
        def cost(i, j, c):
            k = (i, j, c, B, D)
            if k not in memo:
                gr = rl.group(d, np_, i, j); ks = gr["ks"]
                if not fits(tuple(int(x) for x in ks), c): memo[k] = 1e30
                else: p, e, lv = rl.run(d, np_, i, j, c, D, B); pk = (lv @ wd).max() / 2 if len(lv) else 0; memo[k] = 1e30 if pk > P.LIM else (p * rl.TC + e * rl.TB) / B + sum(cells[q] * x for q, x in zip(ks, c)) / 2 / 64 * rl.TW + float(gr["cross"] @ wd) / 2 * rl.TS
            return memo[k]
        fam = {}
        for i in range(top):
            for j in range(i + 1, top + 1):
                gr = rl.group(d, np_, i, j); n = [int(x) for x in gr["cnt"]]; fr = [L[k][5] for k in gr["ks"]]
                if sum(tl[k] for k in gr["ks"]) > 250: break
                if i == 0 and j == top: continue
                vs = {tuple(min(v, -(-v // T)) if f else 1 for v, f in zip(n, fr)) for T in {-(-v // r) for v in set(n) for r in range(1, min(v, 130) + 1)}}; vs = [c for c in vs if sum(tl[k] * x for k, x in zip(gr["ks"], c)) <= 250]; q = sorted((cost(i, j, c), c) for c in vs)[:3]
                if q and q[0][0] < 1e29: fam[i, j] = [x for x in q if x[0] < 1e29]
        def dp(v):
            f = [0.0] + [1e30] * top; b = [None] * (top + 1)
            for j in range(1, top + 1):
                for i in range(j):
                    if (i, j) in v and f[i] + v[i, j] < f[j]: f[j], b[j] = f[i] + v[i, j], i
            r = [1e30] * top + [0.0]
            for i in range(top - 1, -1, -1):
                for j in range(i + 1, top + 1):
                    if (i, j) in v: r[i] = min(r[i], v[i, j] + r[j])
            return f, r, b
        val = {k: q[0][0] for k, q in fam.items()}; f, r, b = dp(val)
        if f[top] > 1e29 or f[top] + base - rl.TB / B > best[0] * 1.03: continue
        for (i, j), q in fam.items():
            if f[i] + val[i, j] + r[j] > 1.03 * f[top]: continue
            gr = rl.group(d, np_, i, j); n = [int(x) for x in gr["cnt"]]; idx = [x for x, k in enumerate(gr["ks"]) if L[k][5] and n[x] > 1]
            for cur in q:
                while True:
                    c = cur[1]; mv = [c[:x] + (c[x] + s,) + c[x + 1:] for x in idx for s in (1, -1) if 1 <= c[x] + s <= n[x]]; mv += [tuple(v + (z == x) - (z == y) for z, v in enumerate(c)) for x in idx for y in idx if x != y and c[y] > 1 and c[x] < n[x]]; nx = min(((cost(i, j, y), y) for y in mv), default=cur)
                    if nx[0] >= cur[0] - 1e-9: break
                    cur = nx
                val[i, j] = min(val[i, j], cur[0])
        f, r, b = dp(val); t = f[top] + base - rl.TB / B
        if t < best[0]: best = (t, (B, D))
    return a, float(first[0][0]), float(best[0]), best[1], len(memo), round(time.time() - t0, 1)
if __name__ == "__main__":
    R = {d: pickle.load(open(f"out/rlscan_{d}.pkl", "rb")) for d in ("R10", "R18", "R34")}; T = {(d, r[0]): r[4][0] for d in R for r in R[d]}; done = {}; t0 = time.time(); EV.update({d: Eval(d) for d in R})
    with mp.get_context("fork").Pool(int(sys.argv[1])) as pool:
        while True:
            todo, pick = set(), {}
            for d, rule, lim in rlnear.SLOTS:
                k = rlnear.KEY[rule]; rk = sorted((r for r in R[d] if min(T[d, r[0]], r[4][0]) <= 1.035 * lim), key=lambda r: (-k(r), r[0]))
                for r in rk:
                    x = (d, r[0])
                    if T[x] <= lim: pick[d, rule, lim] = r[0]; todo |= {x} - set(done); break
                    if x not in done: todo.add(x)
            print("round: to refine", len(todo), round(time.time() - t0), "s", flush=True)
            if not todo: break
            for a, f0, f1, bd, n, w in pool.imap_unordered(fine, sorted(todo), chunksize=1): done[a] = (f0, f1); T[a] = min(T[a], f1); print("  ", a, round(f0, 2), round(f1, 2), bd, n, w, flush=True)
    out = []
    for (d, rule, lim), ch in pick.items(): c = pack.cores(d, ch, (1,) * len(S.layers(d, ch))); out.append(dict(depth=d, rule=rule, limit=lim, channels=ch, weights=S.weights(d, ch), macs=S.macs(d, ch), cores_one_copy=S.cores(d, ch), fits_242=c is not None, time_us=T[d, ch], first_estimate_us=done[d, ch][0])); print(out[-1])
    json.dump(dict(picks=out, refined=len(done), largest_gain=max(1 - b / a for a, b in done.values())), open(sys.argv[2], "w"), indent=1); print("refined", len(done), "largest gain", max(1 - b / a for a, b in done.values()))
