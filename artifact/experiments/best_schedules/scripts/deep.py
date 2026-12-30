""
import sys; A = sys.argv[1:]; sys.argv = ["select2.py", A[0], "none", "none", "1", "none"]
import select2
from select2 import *
arch, N, K, GL, NW, OUT = A[0], int(A[1]), int(A[2]), A[3], int(A[4]), A[5]; MU = (0.0, .3, .6, 1.5, 1e6) if K == 64 else (0.0, .6, 1.5, 4.0, 1e6); STEPS = int(os.environ.get("STEPS", 64)); LS = int(os.environ.get("LS", 10))
BB = [b for b in BS if K % b == 0]; n = net(arch, N); wt = watts(N); PoolN = None
def cost(groups, B, D):
    ""
    P = I = 0; kept = buf = 0.0
    for a, b, c in groups:
        p, e, pk = n.run(a, b, c, D, B)
        if pk > LIM: return None
        P += p; I += e; kept += n.kept(a, b, D); buf += n.group(a, b)["buf"]
    return P, I, kept, buf
_ks = {}
def knap(a, b, c):
    ""
    k = (a, b, c)
    if k not in _ks:
        g = n.group(a, b); st = {0: (0.0, ())}
        for x, nm in enumerate(g["names"]):
            if nm is None: continue
            q = n.layer_tiles(a, b, x, c[x]); w = float(g["bytes1"][x]) * c[x]; new = dict(st)
            for s, (v, L_) in st.items():
                if s + q <= N and (s + q not in new or new[s + q][0] < v + w): new[s + q] = (v + w, L_ + (nm,))
            st = new
        out, top = [], -1.0
        for s in sorted(st):
            if st[s][0] > top: top = st[s][0]; out.append((s, st[s][0], st[s][1]))
        _ks[k] = out
        if len(_ks) > 3000: _ks.pop(next(iter(_ks)))
    return _ks[k]
_bs = {}
def best_stay(groups):
    ""
    key = tuple(groups)
    if key in _bs: return _bs[key]
    T = [n.tiles(a, b, c) for a, b, c in groups]; Kn = [knap(a, b, c) for a, b, c in groups]; best = (0.0, ())
    if max(T) > N: _bs[key] = None; return None
    if sum(T) <= N: _bs[key] = (1e18, "resident"); return _bs[key]
    for S in range(1, N + 1):
        F = np.full(S + 1, -np.inf); F[0] = 0.0; tr = []
        for t, kn in zip(T, Kn):
            low = t - (N - S); new = np.full(S + 1, -np.inf); who = np.zeros(S + 1, int)
            c0 = [i for i, x in enumerate(kn) if x[0] <= S and x[0] >= low]
            if len(c0) > 160: c0 = c0[::len(c0) // 160 + 1] + [c0[-1]]
            for i in c0: q = kn[i][0]; v = F[:S + 1 - q] + kn[i][1]; m = v > new[q:]; new[q:][m] = v[m]; who[q:][m] = i
            tr.append(who); F = new
        s = int(np.argmax(F))
        if F[s] > best[0]:
            keep, x = [], s
            for who, kn in zip(tr[::-1], Kn[::-1]): i = who[x]; keep += kn[i][2]; x -= kn[i][0]
            best = (float(F[s]), tuple(sorted(keep)))
    _bs[key] = best
    if len(_bs) > 20000: _bs.clear()
    return best
def value(groups, B, D, mu):
    q = cost(groups, B, D)
    if q is None: return None
    s = best_stay(groups)
    if s is None: return None
    P, I, kept, buf = q; w = 0.0 if s[1] == "resident" else sum(float((n.group(a, b)["bytes1"] * np.array(c)).sum()) for a, b, c in groups) - s[0]
    t, e = closed(n, N, K, B, P, I, w, kept, buf, dram=not (s[1] == "resident" and len(groups) == 1)); return J(mu, t, e), t, e, s[1]
_fm = {}
def fam(a, b):
    if (a, b) not in _fm: _fm[a, b] = family(n, a, b, N)
    return _fm[a, b]
def climb(arg):
    ""
    G, B, D, mu = arg; G = [(a, b, tuple(int(x) for x in c)) for a, b, c in G]; best = value(G, B, D, mu); t0 = time.time()
    if best is None: return []
    for _round in range(12):
        old = best[0]; C = [(G, b_, d) for b_ in BB for d in ([D] if b_ != B else (range(1, 49) if not os.environ.get("DS_X") else sorted(set(DS) | set(range(max(1, D - 8), D + 9)))))]
        for i, (a, b, c) in enumerate(G):
            F = fam(a, b); at = int(np.argmin([abs(n.tiles(a, b, x) - n.tiles(a, b, c)) for x in F]))
            for x in F[max(0, at - 4):at + 5]: C.append((G[:i] + [(a, b, x)] + G[i + 1:], B, D))
        for i in range(len(G) - 1):
            for d in (-2, -1, 1, 2):
                m = G[i][1] + d; a, b = G[i][0], G[i + 1][1]
                if a < m < b and n.tiles(a, m, None) <= N and n.tiles(m, b, None) <= N and n.seg[a] == n.seg[m - 1] and n.seg[m] == n.seg[b - 1]:
                    f1, f2 = fam(a, m), fam(m, b)
                    near = lambda F, T: F[int(np.argmin([abs(max(x) - T) for x in F]))]
                    for x in {near(f1, max(G[i][2])), f1[-1]}:
                        for y in {near(f2, max(G[i + 1][2])), f2[-1]}: C.append((G[:i] + [(a, m, x), (m, b, y)] + G[i + 2:], B, D))
        for g_, b_, d_ in C:
            v = value(g_, b_, d_, mu)
            if v and v[0] < best[0] * (1 - 1e-9): best, Gn, Bn, Dn = v, g_, b_, d_; G_, B_, D_ = Gn, Bn, Dn
        if best[0] >= old * (1 - 1e-9) or time.time() - t0 > 600: break
        G, B, D = list(G_), B_, D_
    return [(G, B, D, best[3], best[1], best[2])]
def sta(arg):
    B, D, mu = arg; r = [(p.groups, B, D, p.stay, p.t, p.e) for p in stationary(n, POOL, N, K, B, D, mu, steps=STEPS)]; POOL.arr.clear(); return r
if __name__ == "__main__":
    t0 = time.time(); POOL = merged(GL)[n.digest]; [h.pop(c) for q in POOL.r.values() for h in q.values() for c in [c for c, v in h.items() if v[2] > LIM]]; T = [(B, D, mu) for B in BB for D in DS for mu in MU]; print(arch, N, K, "ns", TB * 1e3, "tasks", len(T), "groups", len(POOL.r), "load", round(time.time() - t0), "s", flush=True); R = []
    with mp.Pool(NW) as P:
        for r in P.imap_unordered(sta, T, chunksize=1): R += r
    print("plans with layers that stay", len(R), "best", {m: round(min(val(m, r[4], r[5]) for r in R), 3) for m in METRICS}, round(time.time() - t0), "s", flush=True); S = {}
    for m, mu in (("time", 0.0), ("energy", 1e6), ("edp", None)):
        seen = set()
        for r in sorted(R, key=lambda r: (val(m, r[4], r[5]), r[4])):
            k = tuple((a, b) for a, b, _c in r[0]) + (r[1], r[2])
            if k in seen or any(c is None for _a, _b, c in r[0]): continue
            seen.add(k); S[m, k] = (r[0], r[1], r[2], mu if mu is not None else r[4] / r[5])
            if len(seen) == LS: break
    with mp.Pool(NW) as P: C = [x for y in P.imap_unordered(climb, list(S.values()), chunksize=1) for x in y]
    PL = [Plan(n, N, K, B, D, g, stay=() if s == "resident" else s) for g, B, D, s, _t, _e in C] + [Plan(n, N, K, B, D, g, stay=s) for m in METRICS for g, B, D, s, t, e in sorted(R, key=lambda r: val(m, r[4], r[5]))[:6]]; o = top(PL, 6)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True); Path(OUT).write_text(json.dumps(dict(arch=arch, N=N, K=K, barrier_ns=TB * 1e3, plans=o), default=float)); print("climbed", len(C), {m: (round(v[0]["t"], 3), round(v[0]["e"], 3), f"B{v[0]['B']} D{v[0]['D']} groups {[tuple(g[:2]) for g in v[0]['groups']]} stay {len(v[0]['stay'])}") for m, v in o.items()}, round(time.time() - t0), "s", flush=True)
