""
from srch import *
from mimarsinan.search.problems.partition.genetic import GeneticSearch
MUS = (0.0, .1, .3, .6, 1.0, 2.0, 4.0, 10.0, 30.0, 1e6); METRICS = ("time", "energy", "edp")
def val(metric, t, e): return dict(time=t, energy=e, edp=t * e)[metric]
class Plan:
    ""
    def __init__(s, n, N, K, B, D, groups, stay=(), ext="ext"):
        s.n, s.N, s.K, s.B, s.D, s.groups, s.stay, s.ext = n, N, K, B, D, groups, tuple(sorted(stay)), ext; P = I = 0; w = kept = buf = tiles = 0.0
        for a, b, c in groups:
            g = n.group(a, b); buf += g["buf"]
            if c is None: p, e, _pk, _r, wb, into = fixed(n, a, N, D, B); kept += n.kept(a, b, D, into); tiles = 1e9
            else: p, e, _pk = n.run(a, b, c, D, B); wb = sum(float(x) * r for x, r, nm in zip(g["bytes1"], c, g["names"]) if nm is None or nm not in s.stay); kept += n.kept(a, b, D); tiles += n.tiles(a, b, c)
            P += p; I += e; w += wb
        s.resident = tiles <= N; s.once = s.resident and len(groups) == 1; w = 0.0 if s.resident else w; load = K if ext != "old" or B == 1 else B; s.passes, s.intervals, s.w, s.kept = P / B, (I - 1) / B, w, kept
        s.t, s.e = closed(n, N, K, B, P, I, w * K / load, kept, buf, dram=not s.once)
    def keys(s):
        cop = {}
        for a, b, c in s.groups:
            g = s.n.group(a, b)
            for nm, r in zip(g["names"], c or (1,) * len(g["names"])):
                if nm is not None: cop[str(nm)] = int(r)
        lc = dict(allocation="resident" if s.resident else "group", copies=cop)
        if s.stay and not s.resident: lc["stationary"] = list(s.stay)
        k = dict(layer_replication=True, carry_buffer_bytes=LIM, layer_copies=lc)
        if len(s.groups) > 1: k["wavefront_group_ends"] = [b - 1 for _a, b, _c in s.groups[:-1]]
        if s.ext != "old": k["unshared_layers_share_passes"] = True
        if s.ext != "old" and not s.resident: k["group_serves_batch"] = True
        if s.B > 1: k["batch_pipeline_slots"] = s.B
        if s.D > 1: k["products_per_barrier"] = s.D
        if s.passes * s.B > 8000: k["max_schedule_passes"] = 131072
        if is_cut(s.n): k["split_wide_layers"] = True
        return k
    def rec(s): return dict(t=s.t, e=s.e, B=s.B, D=s.D, passes=s.passes, barriers=s.intervals, load_B=s.w, kept_B=s.kept, resident=s.resident, once=s.once, groups=[(a, b, c) for a, b, c in s.groups], stay=s.stay, keys=s.keys())
def is_cut(n):
    ""
    m = json.loads((PB_ / f"out/struct/{n.arch}.json").read_text()); return n.digest != m[max(m, key=int)]
def front(plans):
    ""
    return {m: min(plans, key=lambda p: (val(m, p.t, p.e), p.t)) for m in METRICS} if plans else {}
def ours(n, pool, N, K, ext="ext", stay=True, rule=False):
    ""
    plans = []; best = []; need = (lambda a, b: True) if ext != "old" else (lambda a, b: b - a == 1 or b < n.nl or n.joins[n.nl - 1])
    for B in [x for x in BS if K % x == 0]:
        for D in (DS if ext == "ext" else (1,)):
            for mu in MUS:
                t = table(n, pool, N, B, D, K, mu, rule=rule, load=K if ext != "old" or B == 1 else B, need=need); r = t and dp(t, n.nl)
                if r: p = Plan(n, N, K, B, D, [(a, b, t[a, b][1]) for a, b in r[1]], ext=ext); plans.append(p); best.append((mu, p))
    if (0, n.nl) in pool.r and need(0, n.nl):
        for B in BS:
            if K % B: continue
            for D in (DS if ext == "ext" else (1,)):
                R, cs = pool.get(n, 0, n.nl, B, D)
                if not len(R): continue
                ok = np.flatnonzero((R[:, 3] <= N) & ((R[:, 4] > 0) if rule else True))
                if not len(ok): continue
                tt = R[ok, 0] / B * TC + R[ok, 1] / B * TB
                for mu in (0.0, 1.0, 1e6): j = J(mu, tt, R[ok, 1] / B * ESYNC + watts(N, False) * tt); plans.append(Plan(n, N, K, B, D, [(0, n.nl, cs[ok[int(j.argmin())]])], ext=ext))
    if stay and ext == "ext" and best:
        for mu in (0.0, 1.0, 1e6) if K == 1 else (0.0, .6, 1e6):
            top = sorted({(p.B, p.D): p for m, p in sorted(best, key=lambda x: -J(mu, x[1].t, x[1].e))}.values(), key=lambda p: J(mu, p.t, p.e))[:3 if K == 1 else 2]
            for p in top: plans += stationary(n, pool, N, K, p.B, p.D, mu)
    if ext == "ext": plans += polish(n, N, K, plans)
    return plans
def polish(n, N, K, plans, keep=8, once=24):
    ""
    out = []; seen = set()
    for m in METRICS:
        for sel, k in (([p for p in plans if not p.once], keep), ([p for p in plans if p.once], once)):
            for p in sorted(sel, key=lambda p: (val(m, p.t, p.e), p.t))[:k]:
                key = (p.B, tuple(p.groups), p.stay)
                if key in seen: continue
                seen.add(key)
                for D in range(2, 49):
                    if D in DS or any(c is not None and n.run(a, b, c, D, p.B)[2] > LIM for a, b, c in p.groups): continue
                    out.append(Plan(n, N, K, p.B, D, p.groups, stay=p.stay))
    return out
def stationary(n, pool, N, K, B, D, mu, steps=16):
    ""
    wt = watts(N); wb = W0 / K + (0 if mu >= 1e5 else mu) * (EW / K + wt * W0 / K) if mu < 1e5 else EW / K + wt * W0 / K; opts = {}; wide = max(n.level_tiles)
    if wide > N: return []
    for (a, b) in pool.r:
        R, cs = pool.get(n, a, b, B, D)
        if not len(R): continue
        g = n.group(a, b); kept = n.kept(a, b, D); t = R[:, 0] / B * TC + R[:, 1] / B * TB + kept * TS + R[:, 2] / K * W0; j = J(mu, t, R[:, 1] / B * ESYNC + kept * EKEPT + g["buf"] * EBUF + R[:, 2] / K * EW + wt * t); o = np.lexsort((R[:, 3], j)); rows = []; least = 1e9
        for i in o:
            if R[i, 3] <= N and R[i, 3] < least: least = R[i, 3]; rows.append(i)
            if len(rows) == 10: break
        for i in rows:
            c = cs[i]; sv = np.full(N + 1, -np.inf); sv[0] = 0; tr = [sv]
            for x, nm in enumerate(g["names"]):
                new = tr[-1].copy()
                if nm is not None:
                    q = n.layer_tiles(a, b, x, c[x])
                    if q <= N: new[q:] = np.maximum(new[q:], tr[-1][:N + 1 - q] + float(g["bytes1"][x]) * c[x])
                tr.append(new)
            opts.setdefault((a, b), []).append((float(j[i]), int(R[i, 3]), c, tr))
    out = []
    for S in sorted({int(round((N - wide) * f / steps)) for f in range(1, steps + 1)} | {N}):
        if S <= 0: continue
        free = N - S; F = [np.full(S + 1, np.inf) for _ in range(n.nl + 1)]; F[0][0] = 0.0; back = {}
        for (a, b) in sorted(opts, key=lambda x: (x[1], x[0])):
            best = np.full(S + 1, np.inf); who = np.zeros(S + 1, int); ks = np.arange(S + 1)
            for r, (jj, T_, c, tr) in enumerate(opts[a, b]):
                v = np.where(T_ - ks <= free, jj - tr[-1][:S + 1] * wb, np.inf); m = v < best; best[m] = v[m]; who[m] = r
            low = np.inf
            for k in range(S + 1):
                if best[k] < low - 1e-12:
                    low = best[k]; new = F[a][:S + 1 - k] + best[k]; m = new < F[b][k:]
                    if m.any(): idx = np.flatnonzero(m); F[b][k + idx] = new[idx]; back.update({(b, int(k + i)): (a, k, int(who[k])) for i in idx})
        s = int(np.argmin(F[n.nl]))
        if not np.isfinite(F[n.nl][s]): continue
        G, keep, b = [], set(), n.nl
        while b:
            a, k, r = back[b, s]; jj, T_, c, tr = opts[a, b][r]; G.append((a, b, c)); names = n.group(a, b)["names"]; left = k
            for x in range(len(names), 0, -1):
                if tr[x][left] != tr[x - 1][left]: keep.add(names[x - 1]); left -= n.layer_tiles(a, b, x - 1, c[x - 1])
            b, s = a, s - k
        if keep: out.append(Plan(n, N, K, B, D, G[::-1], stay=keep))
    return out
class Spans_:
    ""
    def __init__(s, t): s.t = t
    def span(s, u, a, b): return True if (a, b) in s.t else None
    def best(s, u, a, b): return (s.t[a, b][0], 0) if (a, b) in s.t else None
def baseline(n, pool, N, K, name, ext, seeds=8, stats=None):
    ""
    need = (lambda a, b: True) if ext != "old" else (lambda a, b: b - a == 1 or b < n.nl or n.joins[n.nl - 1]); plans = []; cand = []
    for B in [x for x in BS if K % x == 0]:
        for D in (DS if ext == "ext" else (1,)):
            for mu in MUS:
                if name == "layer" and mu: continue
                t = table(n, pool, N, B, D, K, mu, rule=True, load=K if ext != "old" or B == 1 else B, need=need)
                if not t: continue
                if name == "layer":
                    G = [(a, a + 1, None if n.level_tiles[a] > N else (1,) * len(n.group(a, a + 1)["cap"])) for a in range(n.nl)]
                    if any(c is not None and (D > 1) and n.run(a, b, c, D, B)[2] > LIM for a, b, c in G): continue
                    plans.append(Plan(n, N, K, B, D, G, ext=ext))
                elif name == "greedy":
                    G = []; a = 0
                    while a < n.nl:
                        b = a + 1
                        while n.level_tiles[a] <= N and b < n.nl and n.level_tiles[b] <= N and n.seg[b] == n.seg[a] and need(a, b + 1) and n.tiles(a, b + 1, None) <= N: b += 1
                        G.append((a, b)); a = b
                    if all(g in t for g in G): plans.append(Plan(n, N, K, B, D, [(a, b, t[a, b][1]) for a, b in G], ext=ext))
                else:
                    r = dp(t, n.nl)
                    if r: cand.append((mu, Plan(n, N, K, B, D, [(a, b, t[a, b][1]) for a, b in r[1]], ext=ext), t, r[0]))
    if name == "compass" and cand:
        run = {}
        for m in METRICS:
            for x in sorted(range(len(cand)), key=lambda i: val(m, cand[i][1].t, cand[i][1].e))[:4]: run[x] = 1
        for x in run:
            mu, p, t, low = cand[x]; got = []
            for sd in range(seeds):
                q = GeneticSearch(Spans_(t), [(0, n.nl)], seed=sd).run()[0]; got.append((sum(t[a, b][0] for a, b in zip(q, q[1:])), q))
            q = min(got)[1]; plans.append(Plan(n, N, K, p.B, p.D, [(a, b, t[a, b][1]) for a, b in zip(q, q[1:])], ext=ext))
            if stats is not None: stats.append(dict(N=N, K=K, ext=ext, B=p.B, D=p.D, mu=mu, exact=low, seeds=[g[0] for g in got]))
    return plans

def s2_group(n, N, a, b, c, _m={}):
    ""
    k = (n.arch, n.digest, a, b, c)
    if k in _m: return _m[k]
    g = n.group(a, b); ps = [0] * (b - a); at = {i: n.lv[i] - a for i in g["m"]}
    for x, js in enumerate(g["keys_of"]): l = at[g["tpl"][js[0]]]; ps[l] = max(ps[l], -(-int(g["ln"][x]) // c[x]))
    C = max(ps); out = []
    for merge in (False, True):
        st, cur = [], 0
        for l, p in enumerate(ps):
            if l and not (merge and cur + p <= C): st.append(st[-1] + 1); cur = p
            else: st.append(st[-1] if l else 0); cur += p
        if merge and st[-1] == b - a - 1: break
        val_, cross = {}, 0.0; rd = {}
        for i in g["m"]:
            for q in n.prod[i]: rd.setdefault(q, set()).add(n.lv[i] - a)
        for i in g["m"]:
            w = int(n.specs[i].output_count) / 2; leaves = n.last.get(i, -1) >= b
            if leaves: cross += w
            if i in rd: ks = (at[i], tuple(sorted(rd[i])), leaves); val_[ks] = val_.get(ks, 0.0) + w
        cross += sum(int(n.specs[q].output_count) / 2 * len(r) for q, r in rd.items() if q not in at)
        items = [(w * (len(r) + (0 if leaves else 1)), w * (st[r[-1]] - st[p] + 1)) for (p, r, leaves), w in val_.items()]; out.append((C, max(np.bincount(st)), st[-1] + 1, items, cross))
    _m[k] = out; return out
def s2_knap(items, cap=40960, unit=64):
    ""
    best = np.zeros(cap // unit + 1)
    for save, room in items:
        r = int(-(-room // unit))
        if r < len(best): best[r:] = np.maximum(best[r:], best[:len(best) - r] + save)
    return float(best[-1])
def s2(n, N, K, part="any", mus=MUS, _f={}, _t={}):
    ""
    wt = watts(N); T = {}; lane = n.lane_us(N) + LINK; e0 = n.base_energy()
    def fam(a, b):
        k = (n.arch, n.digest, a, b)
        if k not in _f: _f[k] = [(c, n.tiles(a, b, c)) for c in family(n, a, b, 740)]
        return _f[k]
    kk = (n.arch, n.digest, N, K)
    if kk in _t: T = _t[kk]
    else:
        for a in range(n.nl):
            if n.level_tiles[a] > N:
                f = fixed(n, a, N, 1, 1); g = n.group(a, a + 1); kept = g["out"] + g["into"] * f[3]; t = f[0] * TC + f[3] * TB + kept * TS + f[4] / K * W0; T[a, a + 1] = [(t, f[3] * ESYNC + kept * EKEPT + f[4] / K * EW, None, f[0], f[3], f[4], kept, 1e9)]; continue
            for b in range(a + 1, n.nl + 1):
                if n.level_tiles[b - 1] > N or n.seg[b - 1] != n.seg[a] or n.tiles(a, b, None) > N: break
                g = n.group(a, b); rows = []
                for c, tl in fam(a, b):
                    if tl > N: break
                    w = float((g["bytes1"] * np.array(c)).sum())
                    for C, br, S, items, cross in s2_group(n, N, a, b, c): kept = cross + sum(i[0] for i in items) - s2_knap(items, LIM); cy = (K + S - 1) / K; t = cy * (C * TC + br * TB) + kept * TS + w / K * W0; rows.append((t, cy * br * ESYNC + kept * EKEPT + g["buf"] * EBUF + w / K * EW, c, cy * C, cy * br, w, kept, tl))
                T[a, b] = rows
        _t.clear(); _t[kk] = T
    if part == "layer": T = {(a, b): [r for r in rows if r[2] is None or max(r[2]) == 1] for (a, b), rows in T.items() if b - a == 1}
    if part == "greedy":
        G = {}; a = 0
        while a < n.nl:
            b = a + 1
            while (a, b + 1) in T: b += 1
            G[a, b] = T[a, b]; a = b
        T = G
    plans = []
    for mu in mus:
        tt = {ab: min((J(mu, r[0], r[1] + wt * r[0]), i) for i, r in enumerate(rows)) for ab, rows in T.items()}; r = dp(tt, n.nl)
        if not r: continue
        G = [(a, b, T[a, b][tt[a, b][1]]) for a, b in r[1]]; t = sum(x[0] for _a, _b, x in G) + lane; e = sum(x[1] for _a, _b, x in G) + e0 + wt * t; plans.append((t, e, G, True))

    for r in T.get((0, n.nl), []):
        dram = r[6] > 0; t = r[0] - r[5] / K * W0 + lane; plans.append((t, r[1] - r[5] / K * EW + e0 + watts(N, dram) * t, [(0, n.nl, r)], dram))
    return {m: (lambda q: dict(t=q[0], e=q[1], groups=[(a, b, x[2]) for a, b, x in q[2]], passes=sum(x[3] for _a, _b, x in q[2]), barriers=sum(x[4] for _a, _b, x in q[2]), kept_B=sum(x[6] for _a, _b, x in q[2]), load_B=0 if len(q[2]) == 1 and q[2][0][1] - q[2][0][0] == n.nl else sum(x[5] for _a, _b, x in q[2]), loads=len(q[2]), dram=q[3]))(min(plans, key=lambda q: (val(m, q[0], q[1]), q[0]))) for m in METRICS}
