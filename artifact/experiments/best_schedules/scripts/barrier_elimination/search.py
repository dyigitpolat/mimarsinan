""
import sys, time, random, glob, multiprocessing as mp
from net import *
COARSE = (1, 2, 4, 8, 16, 32); FINE = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64); BS = (1, 2, 4, 8, 16); LIM = int(__import__("os").environ.get("BUF_KB", 40)) * 1024; EVALS, SINGLE = 120, 25
TC, TB, TW, EW, WATT = 8 / 91, .465, 1 / 2912, .3479e-3, 57.35e-3; NC, SIDE, NW, OD = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]); once = SIDE == "once"; NET = {}
def net(a):
    if a not in NET: NET.clear(); NET[a] = Net(a, cores=NC)
    return NET[a]
def old(a):
    out = {}; F = glob.glob(str(R / f"replication_pricing/out/arch_m_{a}_B*.pkl")) + glob.glob(str(R / f"filling_networks/price/out/arch_o13n242_{a}_B*.pkl")) + (glob.glob(str(R / f"dram_interface/out/arch_n{NC}.pkl")) if a == "R18-w100" else []) + glob.glob(str(R / f"replication_pricing/out/arch_n{NC}_{a}_B*.pkl"))
    for f in F:
        for (ls, _k), v in pickle.load(open(f, "rb"))["groups"].items():
            s = out.setdefault(tuple(ls), set())
            for c in (v.get("arch") or {}).values(): s |= {tuple(int(x) for x in q) for q in (c or {})}
            if v.get("fill"): s.add(tuple(int(x) for x in v["fill"][0]))
    if once:
        import json
        for j in json.load(open(R / "equal_area/out/jobs_single.json")):
            if j["arch"] == a and j["N"] == NC: n = net(a); g = n.group(n.wl); q = (j["keys"].get("layer_copies") or {}).get("copies"); out.setdefault(n.wl, set()).add(tuple(1 if l is None else int(q.get(str(l), 1)) for l in g["layer"])) if q else None
    for f in glob.glob(str(SH / f"out/search2/{SIDE}_N{NC}_{a}.pkl")):
        n = net(a); head = n.wl[-1]; k = len(n.group((head,))["layer"])
        for ls, g in pickle.load(open(f, "rb"))["groups"].items():
            cs = {r[4] for rows in g.values() for r in rows}; out.setdefault(ls, set()).update(cs)
            if ls[-1] == n.wl[-2]: out.setdefault((*ls, head), set()).update(c + (1,) * k for c in cs)
    return out
def task(arg):
    a, ls, seeds = arg; n = net(a); g = n.group(ls); N = [int(x) for x in g["n"]]; cap = [x if l is not None else 1 for x, l in zip(N, g["layer"])]; cells = [int(x) for x in g["cells"]]; room = NC - (n.own_tiles if once else 0); idx = [i for i in range(len(N)) if cap[i] > 1]
    rnd = random.Random(20261229); t0 = time.time(); cnt = 0; area = lambda c: sum(x * y for x, y in zip(cells, c)) / 16384; W = lambda c: sum(x * y for x, y in zip(cells, c)) / 2; fitc = {}
    def fits(c):
        if c not in fitc: t = None if area(c) > room else n.tiles(ls, c); fitc[c] = t is not None and t <= room
        return fitc[c]
    fam = {tuple(min(cp, -(-x // T)) for x, cp in zip(N, cap)) for T in {-(-x // r) for x in N for r in range(1, x + 1)}} | {c for c in seeds if len(c) == len(N) and all(x <= y for x, y in zip(c, cap))}; fam = [c for c in sorted(fam) if fits(c)]
    if not fam: return a, ls, {}, 0, 0.0
    pool = set()
    for B in BS:
        for D in COARSE:
            def cost(c, k):
                p, e, pk = n.run(ls, c, D, B, once)
                if pk > LIM: return None
                t = (p * TC + e * TB) / B + (0 if once else W(c) * TW / k[0]); return t + k[1] * (WATT * t + e * 1e-3 / B + (0 if once else W(c) * EW / k[0]))
            KS = [(1, 0)] if once else [(1, 0)] * (B == 1) + [(16, 0), (64, 0), (64, 3)]
            for k in KS:
                sc = [(v, c) for c in fam if (v := cost(c, k)) is not None]; cnt += len(fam)
                if not sc: continue
                sc.sort(); best = cur = sc[0]; pool |= {c for _, c in sc[:3]}; left = EVALS * (SINGLE if once else 1)
                while left > 0 and idx:
                    while left > 0:
                        c = cur[1]; mv = [c[:i] + (c[i] + d,) + c[i + 1:] for i in idx for d in (1, -1) if 1 <= c[i] + d <= cap[i]]; pr = [(i, j) for i in idx for j in idx if i != j and c[i] < cap[i] and c[j] > 1]; rnd.shuffle(pr)
                        for i, j in pr[:20]: y = list(c); y[i] += 1; y[j] -= 1; mv.append(tuple(y))
                        nx = min(((v, y) for y in mv if fits(y) and (v := cost(y, k)) is not None), default=None); left -= len(mv); cnt += len(mv)
                        if nx is None or nx[0] >= cur[0] - 1e-9: break
                        cur = nx
                    if cur[0] < best[0] - 1e-9: best = cur
                    pool.add(cur[1])
                    y = list(best[1])
                    for _ in range(rnd.randint(1, 4)): i = rnd.choice(idx); y[i] = max(1, min(cap[i], y[i] + rnd.choice((-2, -1, 1, 2))))
                    y = tuple(y); v = cost(y, k) if fits(y) else None; left -= 1; cnt += 1; cur = (v, y) if v is not None else best
                    if v is None and left > 0: left -= 5
                pool.add(best[1])
    out = {}
    for B in BS:
        for D in FINE:
            rows = []
            for c in pool:
                p, e, pk = n.run(ls, c, D, B, once); cnt += 1
                if pk <= LIM: rows.append((p, e, W(c), pk, c))
            rows.sort(); keep = []
            for r in rows:
                if not any(q[0] <= r[0] and q[1] <= r[1] and q[2] <= r[2] for q in keep): keep.append(r)
            if keep: out[B, D] = keep
    n.rc.clear(); return a, ls, out, cnt, time.time() - t0
if __name__ == "__main__":
    OD.mkdir(parents=True, exist_ok=True); T = []; t0 = time.time()
    for a in sys.argv[5].split(","):
        if (OD / f"{SIDE}_N{NC}_{a}.pkl").exists(): continue
        n = net(a); o = old(a); every = set().union(*o.values()) if once and o else set()
        for i in range(len(n.wl)):
            for j in range(i + 1, len(n.wl) + 1):
                ls = n.wl[i:j]; g = n.group(ls)
                if once and ls != n.wl: continue
                if g["cells"].sum() / 16384 > NC or n.tiles(ls, (1,) * len(g["n"])) is None: break
                T.append((a, ls, o.get(ls, set()) if not once else every))
    left = {a: sum(1 for t in T if t[0] == a) for a in {t[0] for t in T}}; res = {a: {} for a in left}; ev = dict.fromkeys(left, 0); T.sort(key=lambda t: (t[0], -len(t[1])))
    with mp.Pool(NW) as p:
        for a, ls, out, c, w in p.imap_unordered(task, T, chunksize=1):
            res[a][ls] = out; ev[a] += c; left[a] -= 1
            if left[a] == 0: pickle.dump(dict(arch=a, N=NC, side=SIDE, evaluations=ev[a], groups=res[a]), open(OD / f"{SIDE}_N{NC}_{a}.pkl", "wb")); print(a, SIDE, NC, "groups", len(res[a]), "evaluations", ev[a], "wall", round(time.time() - t0), flush=True)
