""
from eng import *
import time, random, multiprocessing as mp
BS = (1, 2, 4, 8, 16); DS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 32, 48, 64, 128); LIM = 40960; DS = tuple(range(1, 49)) + (56, 64, 96, 128) if os.environ.get("ALL_D") else DS; LIM = int(os.environ.get("LIM_B", LIM)); BS = tuple(int(x) for x in os.environ["BS_X"].split(",")) if os.environ.get("BS_X") else BS; DS = tuple(int(x) for x in os.environ["DS_X"].split(",")) if os.environ.get("DS_X") else DS; NEAR, ROUNDS, PAIRS, TOPG = 1.05, int(os.environ.get("ROUNDS", 4)), 3, 24
OBJ = ((64, 0.0), (64, .6), (64, 1.5), (64, 4.0), (64, 1e6), (16, 0.0), (16, 1.5), (16, 1e6), (1, 0.0), (1, 1.0), (1, 1e6))
if os.environ.get("ONLY_K"): OBJ = tuple(o for o in OBJ if str(o[0]) in os.environ["ONLY_K"].split(","))
W = {}
def net(a, N):
    m = W.setdefault(("m", a), json.loads((PB_ / f"out/struct/{a}.json").read_text())); k = (a, m[str(N)])
    if k not in W: W[k] = Net2(a, N)
    return W[k]
def J(mu, t, e): return e if mu >= 1e5 else t + mu * e
def value(n, a, b, N, B, K, mu, p, e, w, once, D):
    ""
    g = n.group(a, b); kept = 0 if once else n.kept(a, b, D); t = p / B * TC + e / B * TB + kept * TS + (0 if once else w / K * W0); return J(mu, t, e / B * ESYNC + kept * EKEPT + g["buf"] * EBUF + (0 if once else w / K * EW) + watts(N, not once) * t)
def family(n, a, b, Nmax):
    g = n.group(a, b); ln, cap = g["ln"], g["cap"]; Ts = sorted({-(-int(x) // r) for x, c in zip(ln, cap) for r in range(1, c + 1)} | {int(max(ln))}, reverse=True); out = []
    for T in Ts:
        c = tuple(min(cp, -(-int(x) // T)) for x, cp in zip(ln, cap))
        if out and c == out[-1]: continue
        if n.tiles(a, b, c) > Nmax: break
        out.append(c)
    return out
def phase_a(arg):
    arch, Nc, a, b, Nmax = arg; n = net(arch, Nc); rows = []; t0 = time.process_time()
    if a + 1 == b and n.level_tiles[a] > Nmax: return a, b, rows, 0, 0.0
    fam = family(n, a, b, Nmax); cnt = 0
    for c in fam:
        for B in BS:
            for D in DS:
                p, e, pk = n.run(a, b, c, D, B); cnt += 1
                if pk <= LIM: rows.append((B, D, c, p, e, pk, True))
                elif D > 1: break
    n.rc.clear(); return a, b, rows, cnt, time.process_time() - t0
def local(arg):
    ""
    arch, N, a, b, B, D, K, mu, once, starts, evals, seed = arg; n = net(arch, N); g = n.group(a, b); cap = g["cap"]; idx = [i for i, x in enumerate(cap) if x > 1]; rnd = random.Random(repr((seed, arch, N, a, b, B, D, K, mu))); by = g["bytes1"]; seen = {}; t0 = time.process_time(); cnt = 0
    def cost(c):
        nonlocal cnt
        if c not in seen:
            if n.tiles(a, b, c) > N: seen[c] = None
            else: p, e, pk = n.run(a, b, c, D, B); cnt += 1; seen[c] = (value(n, a, b, N, B, K, mu, p, e, float((by * c).sum()), once, D), p, e, pk) if pk <= LIM else None
        return seen[c]
    best = None
    for s in starts:
        cur = (cost(s), s)
        if cur[0] is None: continue
        if best is None or cur[0][0] < best[0][0]: best = cur
    if best is None or not idx: return [], cnt, 0.0
    cur = best; kicks = 0
    while cnt < evals and len(seen) < 6 * evals and kicks < evals // 4:
        kicks += 1
        while cnt < evals and len(seen) < 6 * evals:
            c = cur[1]; mv = [c[:i] + (c[i] + d,) + c[i + 1:] for i in idx for d in (1, -1) if 1 <= c[i] + d <= cap[i]]; pr = [(i, j) for i in idx for j in idx if i != j and c[i] < cap[i] and c[j] > 1]; rnd.shuffle(pr)
            for i, j in pr[:12]: y = list(c); y[i] += 1; y[j] -= 1; mv.append(tuple(y))
            nx = min(((v[0], y) for y in mv if (v := cost(y)) is not None), default=None)
            if nx is None or nx[0] >= cur[0][0] - 1e-9: break
            cur = (seen[nx[1]], nx[1])
        if cur[0][0] < best[0][0] - 1e-9: best = cur
        y = list(best[1])
        for _ in range(rnd.randint(1, 4)): i = rnd.choice(idx); y[i] = max(1, min(cap[i], y[i] + rnd.choice((-2, -1, 1, 2))))
        y = tuple(y); v = cost(y); cur = (v, y) if v is not None else best
    ok = sorted((v[0], c, v) for c, v in seen.items() if v is not None)[:12]; rows = [(B, D, c, v[1], v[2], v[3], False) for _x, c, v in ok]
    for _x, c, _v in ok[:4]:
        i = DS.index(D)
        for D2 in DS[max(0, i - 2):i + 3]:
            if D2 != D: p, e, pk = n.run(a, b, c, D2, B); cnt += 1; rows += [(B, D2, c, p, e, pk, False)] if pk <= LIM else []
    n.rc.clear(); return rows, cnt, time.process_time() - t0
class Pool:
    ""
    def __init__(s): s.r = {}; s.arr = {}
    def add(s, a, b, rows):
        q = s.r.setdefault((a, b), {})
        for B, D, c, p, e, pk, fam in rows:
            h = q.setdefault((B, D), {})
            if c not in h or (fam and not h[c][3]): h[c] = (p, e, pk, fam); s.arr.pop((a, b, B, D), None)
    def get(s, n, a, b, B, D):
        k = (a, b, B, D)
        if k not in s.arr:
            h = s.r.get((a, b), {}).get((B, D), {}); by = n.group(a, b)["bytes1"] if h else None; cs = list(h)
            s.arr[k] = (np.array([(h[c][0], h[c][1], float((by * c).sum()), n.tiles(a, b, c), h[c][3]) for c in cs], float).reshape(-1, 5), cs)
        return s.arr[k]
def fixed(n, l, N, D, B, _c={}):
    k = (n.arch, n.digest, l, N, D, B)
    if k not in _c: _c[k] = n.loads(l, N, D, B)
    return _c[k]
def table(n, pool, N, B, D, K, mu, rule=False, load=None, need=lambda a, b: True):
    ""
    out = {}; load = load or K; wt = watts(N)
    for a in range(n.nl):
        if n.level_tiles[a] > N:
            f = fixed(n, a, N, D, B)
            if f is None: return None
            p, e, _pk, _r, w, into = f; kept = n.kept(a, a + 1, D, into); t = p / B * TC + e / B * TB + kept * TS + w / load * W0; out[a, a + 1] = (J(mu, t, e / B * ESYNC + kept * EKEPT + w / load * EW + wt * t), None, p, e, w, kept); continue
        for b in range(a + 1, n.nl + 1):
            if (a, b) not in pool.r: break
            if not need(a, b): continue
            R, cs = pool.get(n, a, b, B, D)
            if not len(R): continue
            ok = R[:, 3] <= N
            if rule: ok &= R[:, 4] > 0
            if not ok.any(): continue
            g = n.group(a, b); kept = n.kept(a, b, D); t = R[:, 0] / B * TC + R[:, 1] / B * TB + kept * TS + R[:, 2] / load * W0; e = R[:, 1] / B * ESYNC + kept * EKEPT + g["buf"] * EBUF + R[:, 2] / load * EW + wt * t; j = np.where(ok, J(mu, t, e), np.inf); i = int(j.argmin()); out[a, b] = (float(j[i]), cs[i], R[i, 0], R[i, 1], R[i, 2], kept)
    return out
def dp(T, nl):
    f = [np.inf] * (nl + 1); f[0] = 0.0; back = [None] * (nl + 1); g = [np.inf] * (nl + 1); g[nl] = 0.0
    for b in range(1, nl + 1):
        for a in range(b):
            if (a, b) in T and f[a] + T[a, b][0] < f[b]: f[b] = f[a] + T[a, b][0]; back[b] = a
    for a in range(nl - 1, -1, -1):
        for b in range(a + 1, nl + 1):
            if (a, b) in T and g[b] + T[a, b][0] < g[a]: g[a] = g[b] + T[a, b][0]
    if not np.isfinite(f[nl]): return None
    path = []; b = nl
    while b: path.append((back[b], b)); b = back[b]
    return f[nl], path[::-1], f, g
if __name__ == "__main__":
    arch, Ns, NW, F = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), Path(sys.argv[4]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1; eff = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0; t0 = time.time(); m = json.loads((PB_ / f"out/struct/{arch}.json").read_text()); cls = {}
    for N in Ns: cls.setdefault(m[str(N)], []).append(N)
    out = dict(arch=arch, Ns=Ns, seed=seed, effort=eff, pools={}, log=[]); warm = [pickle.load(open(f, "rb")) for f in sys.argv[7].split(",")] if len(sys.argv) > 7 else []; ev = 0; cpu = 0.0
    with mp.Pool(NW) as P:
        for dg, group_ns in cls.items():
            N0 = group_ns[0]; Nmax = max(group_ns); n = net(arch, N0); pool = Pool()
            for w in warm:
                for ab, q in w["pools"].get(dg, {}).items(): pool.add(*ab, [(B, D, c, *v) for (B, D), h in q.items() for c, v in h.items()])
            T = []
            if not warm:
                for a in range(n.nl):
                    if n.level_tiles[a] > Nmax: continue
                    for b in range(a + 1, n.nl + 1):
                        if n.level_tiles[b - 1] > Nmax or n.seg[b - 1] != n.seg[a] or n.tiles(a, b, None) > Nmax: break
                        T.append((arch, N0, a, b, Nmax))
                for a, b, rows, c, w in P.imap_unordered(phase_a, sorted(T, key=lambda x: x[2] - x[3]), chunksize=1): pool.add(a, b, rows); ev += c; cpu += w
            print(arch, dg, "cores", min(group_ns), "to", Nmax, "groups", len(pool.r), "rule rows counted", ev, "cpu s", round(cpu), "wall", round(time.time() - t0), flush=True); done = set()
            for rnd_ in range(ROUNDS):
                tasks = []; best = {}
                for N in group_ns:
                    for K, mu in OBJ:
                        vals = []
                        for B in [x for x in BS if K % x == 0]:
                            for D in DS:
                                t = table(n, pool, N, B, D, K, mu)
                                r = t and dp(t, n.nl)
                                if r: vals.append((r[0], B, D, t, r))
                        if not vals: continue
                        vals.sort(key=lambda v: v[:3]); best[N, K, mu] = vals[0][0]
                        for v, B, D, t, r in vals[:PAIRS]:
                            f, g = r[2], r[3]; near = sorted((f[a] + x[0] + g[b], a, b) for (a, b), x in t.items() if x[1] is not None and f[a] + x[0] + g[b] <= NEAR * v)[:TOPG]
                            for _v, a, b in near:
                                key = (N, a, b, B, D, K, mu, False)
                                if key in done or not any(c > 1 for c in n.group(a, b)["cap"]): continue
                                done.add(key); R, cs = pool.get(n, a, b, B, D); gg = n.group(a, b); kept = n.kept(a, b, D); tt = R[:, 0] / B * TC + R[:, 1] / B * TB + R[:, 2] / K * W0; e = R[:, 1] / B * ESYNC + R[:, 2] / K * EW + watts(N) * tt; j = np.where(R[:, 3] <= N, J(mu, tt, e), np.inf); o = [cs[i] for i in np.argsort(j)[:3] if np.isfinite(j[i])]; tasks.append((arch, N, a, b, B, D, K, mu, False, o, int(600 * eff), seed))

                    if (0, n.nl) in pool.r and n.tiles(0, n.nl, None) <= N:
                        for K, mu in OBJ:
                            vals = []
                            for B in [x for x in BS if K % x == 0]:
                                for D in DS:
                                    R, cs = pool.get(n, 0, n.nl, B, D)
                                    if not len(R): continue
                                    tt = R[:, 0] / B * TC + R[:, 1] / B * TB; j = np.where(R[:, 3] <= N, J(mu, tt, R[:, 1] / B * ESYNC + watts(N, False) * tt), np.inf); i = np.argsort(j)[:4]; vals.append((j[i[0]], B, D, [cs[x] for x in i if np.isfinite(j[x])]))
                            vals = sorted(v for v in vals if np.isfinite(v[0])); best[N, K, mu, "once"] = vals[0][0] if vals else None
                            for v, B, D, o in vals[:PAIRS + 1]:
                                key = (N, 0, n.nl, B, D, K, mu, True)
                                if key not in done: done.add(key); tasks.append((arch, N, 0, n.nl, B, D, K, mu, True, o, int(4000 * eff), seed))
                out["log"].append((dg, rnd_, best, len(tasks))); print(" round", rnd_, "tasks", len(tasks), "wall", round(time.time() - t0), flush=True)
                if not tasks: break
                for (x, (rows, c, w)) in zip(tasks, P.imap(local, tasks, chunksize=4)): pool.add(x[2], x[3], rows); ev += c; cpu += w
            out["pools"][dg] = pool.r
    out.update(evaluations=ev, cpu_s=cpu, wall_s=time.time() - t0); F.parent.mkdir(parents=True, exist_ok=True); pickle.dump(out, open(F, "wb")); print(arch, "done, evaluations", ev, "cpu s", round(cpu), "wall", round(time.time() - t0), flush=True)
