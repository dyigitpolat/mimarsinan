""
import json, sys, glob, pickle, hashlib, numpy as np
from net import *
TS, T0, W0 = 2 / 9, 8 / 91e6 * 1e9, 1e3 / 2912; REST = json.load(open(SH / "clock/rest.json")); C = dict(fill="R10-s128_224_256_256", near="R18-s64_128_128_256", x07="R18-w071", x1="R18-w100"); STEPS = (T0, 60, 44, 30, 22, 11, 16 / 3); wb = lambda s: max(s / 256, TS)
POINTS = [("a", s, 465, W0) for s in STEPS] + [("b", s, b, wb(s)) for b in (465, 100, 2000) for s in STEPS]
def one(a):
    f = SH / f"clock/all_{a}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    n = Net(a); ls = n.wl; g = n.group(ls); cap = [int(x) if l is not None else 1 for x, l in zip(g["n"], g["layer"])]; seen = {(1,) * len(cap)}; todo = list(seen); rows = {}
    while todo:
        c = todo.pop()
        for i in range(len(c)):
            y = c[:i] + (c[i] + 1,) + c[i + 1:]
            if y[i] <= cap[i] and y not in seen and (t := n.tiles(ls, y)) is not None and t <= n.cores: seen.add(y); todo.append(y)
    for B in (1, 2, 4, 8, 16):
        for D in range(1, 65):
            q = sorted((p, e, 0.0, pk, c) for c in seen for p, e, pk in [n.run(ls, c, D, B)] if pk <= 40960); keep = []
            for r in q:
                if not keep or r[1] < keep[-1][1]: keep.append(r)
            if keep: rows[B, D] = keep
    pickle.dump({ls: rows}, open(f, "wb")); return {ls: rows}
def many(a):
    G = {}
    for f in [SH / f"out/b40/f/rewrite_N242_{a}.pkl"] + sorted((SH / "clock/f").glob(f"*/rewrite_N242_{a}.pkl")):
        for ls, g in pickle.load(open(f, "rb"))["groups"].items():
            for bd, rows in g.items(): G.setdefault(ls, {}).setdefault(bd, set()).update(rows)
    return {ls: {bd: sorted(r) for bd, r in g.items()} for ls, g in G.items()}
class Best:
    def __init__(s, n, a):
        s.name, s.net, s.multi = n, Net(a), n in ("x07", "x1"); s.G = many(a) if s.multi else one(a); s.arr = {(ls, bd): (np.array([r[:4] for r in rows], float), [r[4] for r in rows]) for ls, g in s.G.items() for bd, rows in g.items()}; s.BD = sorted({bd for _ls, bd in s.arr}); s.x = {ls: (s.net.group(ls)["out"] + s.net.group(ls)["into"]) * TS * 1e-3 if s.multi else 0.0 for ls in s.G}; s.rest = REST[a]; s.a = a
    def at(s, step, bar, w, K):
        k = (round(step, 12), bar, round(w, 12), K); s.memo = getattr(s, "memo", {})
        if k not in s.memo: s.memo[k] = s.search(step, bar, w, K)
        return s.memo[k]
    def search(s, step, bar, w, K):
        wl = s.net.wl; best = (9e9,)
        for B, D in s.BD:
            if K % B: continue
            dp = {0: (0.0, ())}
            def group(ls):
                q = s.arr.get((ls, (B, D)))
                if q is None: return None
                r, cs = q; t = (r[:, 0] * step + r[:, 1] * bar) * 1e-3 / B + r[:, 2] / K * w * 1e-3 + s.x[ls]; i = int(t.argmin()); return t[i], ls, cs[i], r[i]
            for j in range(1, len(wl) + 1):
                o = [(dp[i][0] + g[0], dp[i][1] + (g[1:],)) for i in range(j) if i in dp and (s.multi or i == 0 and j == len(wl)) and (g := group(tuple(wl[i:j]))) is not None]
                if o: dp[j] = min(o, key=lambda v: v[0])
            if len(wl) not in dp: continue
            t, sel = dp[len(wl)]
            if s.multi and sum(s.net.tiles(ls, c) for ls, c, _r in sel) <= 242: continue
            t += s.rest - bar * 1e-3 / B
            if t < best[0]: best = (t, B, D, sel)
        return best
def keys(b, B, D, sel):
    n = b.net; cop = {int(l): int(r) for ls, c, _r in sel for l, r in zip(n.group(ls)["layer"], c) if l is not None}; k = dict(layer_replication=True, carry_buffer_bytes=40960, layer_copies=dict(allocation="group" if b.multi else "resident", copies={str(l): cop[l] for l in sorted(cop)}), unshared_layers_share_passes=True, max_schedule_passes=32768)
    if b.multi: k["group_serves_batch"] = True; k["wavefront_group_ends"] = [n.levels.index(ls[-1]) for ls, _c, _r in sel][:-1]
    if B > 1: k["batch_pipeline_slots"] = B
    if D > 1: k["products_per_barrier"] = D
    return k
if __name__ == "__main__":
    X = {n: Best(n, a) for n, a in C.items()}; J = {}; T = json.load(open(SH / "table.json"))["designs"]; plans = {j["id"]: j for f in (SH / "out/b40").glob("j_*.json") for j in json.load(open(f))}; R = {}
    def add(n, k, point, K, est, role):
        key = json.dumps([C[n], k], sort_keys=True); j = J.setdefault(key, dict(id=f"{n}_{hashlib.sha256(key.encode()).hexdigest()[:10]}", arch=C[n], side="rewrite" if n in ("x07", "x1") else "once", keys=k, B=k.get("batch_pipeline_slots", 1), points=[], ks=[], N=242)); p = [round(float(v), 9) for v in point]
        if p not in j["points"]: j["points"].append(p)
        if K not in j["ks"]: j["ks"].append(K)
        R[f"{n}|{role}|{K}|" + "|".join(map(str, p))] = dict(job=j["id"], closed_form_us=est)
    for K in (64, 16):
        for n in X:
            t = plans[T[n]["batches"][str(K)]["plan"]]["keys"]
            for rd, s, b, w in POINTS:
                add(n, {**t, "max_schedule_passes": 32768}, (s, b, w), K, None, "table"); q = X[n].at(s, b, w, K); add(n, keys(X[n], *q[1:]), (s, b, w), K, q[0], "best"); print(K, n, rd, round(s, 2), b, round(q[0], 2), "B", q[1], "D", q[2], "groups", len(q[3]), flush=True)
    E = {}
    for K in (64, 16):
        for rd, bar in (("a", 465), ("b", 465), ("b", 100), ("b", 2000)):
            w = (lambda s: W0) if rd == "a" else wb
            for m in ("x07", "x1"):
                for o in ("fill", "near"):
                    g = lambda s: X[m].at(s, bar, w(s), K)[0] - X[o].at(s, bar, w(s), K)[0]; f = lambda s: X[m].at(s, bar, w(s), K)[0] / X[o].at(s, bar, w(s), K)[0]; a, z = f(16 / 3), f(T0); grid = sorted(STEPS)
                    if a < 1: E[f"{m}|{o}|batch {K}|{rd}|{bar}"] = dict(step_ns=None, why=f"faster over the whole range, {a:.3f} at 5.33 ns"); print(m, o, K, rd, bar, "faster everywhere", round(a, 3), flush=True); continue
                    if z > 1: E[f"{m}|{o}|batch {K}|{rd}|{bar}"] = dict(step_ns=None, why=f"slower at 87.9 ns already, {z:.3f}"); print(m, o, K, rd, bar, "slower at the nominal step", round(z, 3), flush=True); continue
                    i = max(i for i, q in enumerate(grid) if g(q) >= 0); lo, hi = grid[i], grid[i + 1]
                    for _ in range(12):
                        s = lo + (hi - lo) * g(lo) / (g(lo) - g(hi))
                        if abs(g(s)) < 1e-9: break
                        lo, hi = (s, hi) if g(s) > 0 else (lo, s)
                    E[f"{m}|{o}|batch {K}|{rd}|{bar}"] = dict(step_ns=s, write_ns=w(s)); print(m, o, K, rd, bar, "equal at", round(s, 2), flush=True)
                    for n in (m, o): q = X[n].at(s, bar, w(s), K); add(n, keys(X[n], *q[1:]), (s, bar, w(s)), K, q[0], f"equal {m} {o}")
    json.dump(list(J.values()), open(sys.argv[1], "w"), indent=0); json.dump(dict(points=R, equal=E), open(sys.argv[2], "w"), indent=0); print(len(J), "plans", sum(len(j["points"]) * len(j["ks"]) for j in J.values()), "prices")
