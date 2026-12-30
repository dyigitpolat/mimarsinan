""
import sys, json, glob, pickle, ctypes, multiprocessing as mp, numpy as np
sys.path[:0] = ["records/refinement/concurrent_writes/scripts", "records/refinement/barrier_elimination/scripts"]; from net import *
OV = Path("records/refinement/concurrent_writes"); X = ctypes.CDLL(str(OV / "scripts/libiover.so")); STEP, BAR, WR, TS, LIM, NCORE = 8 / 91, .465, 1e3 / 2912 * 1e-3, 2 / 9 * 1e-3, 40960, 242
MU = float(__import__("os").environ.get("MU", 0)); IX = {}; BS, DS, CAP = (4, 8, 16), (3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 24), 1 << 16; REST = {"R18-w071": 5.12549, "R18-w100": 6.189074}
F = ("B", "D", "P", "E", "tiles", "W", "in", "out", "base0", "base1", "slack0", "slack1", "once1", "peak0", "peak1", "hd0", "hd1", "hf0", "hf1"); NETS = {}; IX.update({k: i for i, k in enumerate(F)})
def profile(n, ls, c, D, B):
    g = n.group(ls); o = (ctypes.c_long * 4)(); k = len(c); P, I, O = (np.zeros(CAP, np.int32) for _ in range(3)); f, l = np.zeros(k, np.int32), np.zeros(k, np.int32)
    if X.iover(len(g["m"]), ip(g["key"]), ip(g["pp"]), ip(g["pi"]), k, ip(np.array(c, np.int32)), D, B, ip(g["w"]), ip(g["ext"]), g["nx"], ip(g["xp"]), ip(g["xi"]), ip(g["wx"]), CAP, ip(P), ip(I), ip(O), ip(f), ip(l), o): return None
    e = o[1]; return o[0], e, o[2] / 2, o[3] / 2, P[:e].copy(), I[:e] / 2, O[:e] / 2, f, l
def fields(n, ls, c, D, B, t):
    q = profile(n, ls, c, D, B)
    if q is None or q[2] > LIM: return None
    p, e, pk0, pk1, P, I, O, f, l = q; g = n.group(ls); by = g["cells"] * np.array(c) / 2; st = P * STEP; tr = (np.roll(I, -1) + np.roll(O, 1)) * TS if e > 1 else (I + O) * TS; sl = np.maximum(st - tr, 0); r = [B, D, p, e, t, by.sum(), I.sum(), O.sum(), p * STEP + e * BAR + (I.sum() + O.sum()) * TS, np.maximum(st, tr).sum() + e * BAR, p * STEP, sl.sum(), (I[0] + O[-1]) * TS if e > 1 else 0.0, pk0, pk1]; hd, hf = [], []
    room = np.ceil(g["cells"] * np.array(c) / 16384) * 8192
    for s in (st, sl):
        rel = np.zeros(e + 1); np.add.at(rel, l + 1, room); rel = np.cumsum(rel)[:e]; a = 0.0
        for i in range(int(l.min()) + 1, e): a = min(a + s[i] / WR, rel[i])
        hd.append(a); cum = np.concatenate([[0], np.cumsum(s)]) / WR; y = 0.0
        for k in np.argsort(f): y = min(y + by[k], cum[f[k]])
        hf.append(y)
    return r + hd + hf
def task(arg):
    a, ls, cs = arg
    if a not in NETS: NETS.clear(); NETS[a] = Net(a)
    n = NETS[a]; rows, al = [], []
    for c in cs:
        t = n.tiles(ls, c)
        if t is None or t > NCORE: continue
        for B in BS:
            for D in DS:
                r = fields(n, ls, c, D, B, t)
                if r: rows.append(r); al.append(c)
    return ls, np.array(rows, float).reshape(-1, len(F)), al
def pool2(a, nw, globs):
    cs = {}
    for f in [f for g in globs for f in glob.glob(g.replace("ARCH", a))]:
        for ls, g in pickle.load(open(f, "rb"))["groups"].items(): cs.setdefault(ls, set()).update(r[4] for rows in g.values() for r in rows)
    T = sorted(((a, ls, sorted(c)[i::6]) for ls, c in cs.items() for i in range(6) if sorted(c)[i::6]), key=lambda t: -len(t[2]) * len(t[1])); G = {}
    with mp.Pool(nw) as p:
        for ls, r, al in p.imap_unordered(task, T): q = G.setdefault(ls, ([], [])); q[0].append(r); q[1].extend(al)
    n0 = sum(len(v[1]) for v in G.values())
    for ls, (r, al) in list(G.items()):
        r = np.concatenate(r); keep = []
        for bd in {(x[0], x[1]) for x in r[:, :2]}:
            i = np.flatnonzero((r[:, 0] == bd[0]) & (r[:, 1] == bd[1])); q = r[i][:, [IX["base0"], IX["base1"], IX["tiles"], IX["W"], IX["peak1"]]]; q[:, 4] = q[:, 4] > LIM; o = np.lexsort(q.T[::-1]); f = []
            for z in o:
                if not f or not (np.array([q[y] for y in f]) <= q[z] + 1e-12).all(1).any(): f.append(z)
            keep += [int(i[z]) for z in f]
        keep.sort(); G[ls] = (r[keep], [al[z] for z in keep])
    print(n0, "candidates before", flush=True); pickle.dump(G, open(OV / f"out/pool_{a}.pkl", "wb")); print(a, "groups", len(G), "allotments", sum(len(c) for c in cs.values()), "candidates", sum(len(v[1]) for v in G.values()), flush=True)
def plan(arg):
    ""
    a, B, D, K, opt = arg; G = POOL; wl = max(G, key=len) if False else WL; R = K / B; w, tr = "W" in opt, "T" in opt; v = lambda r, k: r[:, IX[k]]; N = {}
    for ls, (r, al) in G.items():
        m = (r[:, 0] == B) & (r[:, 1] == D) & (v(r, "peak1" if tr else "peak0") <= LIM)
        if m.any(): i = np.flatnonzero(m); q = r[i]; sl = v(q, "slack1" if tr else "slack0") + (v(q, "E") * BAR if "Z" in opt else 0); N[ls] = dict(i=i, base=R * v(q, "base1" if tr else "base0") + (v(q, "once1") if tr else 0) + MU * .3479e-3 * (R * (v(q, "in") + v(q, "out")) + v(q, "W")), slack=R * sl / WR * w, free=(NCORE - v(q, "tiles")) * w, t=v(q, "tiles"), W=v(q, "W"), hd=v(q, "hd1" if tr else "hd0") * w, hf=v(q, "hf1" if tr else "hf0") * w)
    L = len(wl); at = {j: [] for j in range(L + 1)}; pos = {l: i for i, l in enumerate(wl)}; best = None
    def close(prev, q):
        early = q["W"][None] * np.minimum(1, prev["free"][:, None] / q["t"][None]); h = np.minimum(np.minimum(early + prev["hd"][:, None], prev["slack"][:, None]), q["W"][None]); return np.minimum(h + q["hf"][None], q["W"][None])
    S = {0: [None]}; order = sorted(N, key=lambda ls: (pos[ls[0]], len(ls))); bk = {}
    for ls in order:
        i, j = pos[ls[0]], pos[ls[-1]] + 1; q = N[ls]
        if i == 0: V = (q["W"] - np.minimum(q["hf"], q["W"])) * WR + q["base"]; b = [None] * len(V)
        else:
            if not at[i]: continue
            p = {k: np.concatenate([x[k] for x in at[i]]) for k in ("V", "free", "slack", "hd")}; ids = [z for x in at[i] for z in x["id"]]
            if len(p["V"]) > 500: o = np.argsort(p["V"]); keep = []; o = np.array(o); f = -1.0; sel = [x for x in o if (p["free"][x] > f and not (f := p["free"][x]) is None)]; sel = list(dict.fromkeys(list(o[:300]) + sel)); p = {k: x[sel] for k, x in p.items()}; ids = [ids[z] for z in sel]
            c = p["V"][:, None] + (q["W"][None] - close(p, q)) * WR; m = c.argmin(0); V = c[m, np.arange(c.shape[1])] + q["base"]; b = [ids[z] for z in m]
        idn = [(ls, int(z)) for z in range(len(V))]
        for z, y in zip(idn, b): bk[z] = y
        at[j].append(dict(V=V, free=q["free"], slack=q["slack"], hd=q["hd"], id=idn))
    if not at[L]: return None
    V = np.concatenate([x["V"] for x in at[L]]); ids = [z for x in at[L] for z in x["id"]]; m = int(V.argmin()); z = ids[m]; sel = []
    while z is not None: sel.append((z[0], int(N[z[0]]["i"][z[1]]))); z = bk[z]
    return float(V[m]) / K + REST[a] - BAR / B, (a, B, D, K, opt), sel[::-1]
def tell(a, res):
    t, (a, B, D, K, opt), sel = res; r = [POOL[ls][0][i] for ls, i in sel]; f = lambda k: sum(x[IX[k]] for x in r); return dict(time_us=t, B=B, D=D, groups=len(sel), passes=f("P") / B, barriers=(f("E") - 1) / B, steps_us=f("P") * STEP / B, barriers_us=(f("E") - 1) * BAR / B, write_us=f("W") * WR / K, transfer_us=(f("in") + f("out")) * TS / B, cores=[int(x[IX["tiles"]]) for x in r], written_B=f("W") / K, moved_B=(f("in") + f("out")) / B, sel=[(list(map(int, ls)), [int(z) for z in POOL[ls][1][i]]) for ls, i in sel])
if __name__ == "__main__":
    cmd, a, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if cmd == "pool": pool2(a, nw, sys.argv[4].split(","))
    else:
        POOL = pickle.load(open(OV / f"out/pool_{a}.pkl", "rb")); WL = Net(a).wl; REST.setdefault(a, json.load(open(OV / "out/rest.json"))[a]); OPT = ("", "W", "T", "WT", "WTZ"); O = {}
        with mp.Pool(nw) as p:
            for r in p.imap_unordered(plan, [(a, B, D, K, o) for K in (64, 16) for o in OPT for B in BS for D in DS]):
                if r and (k := (r[1][3], r[1][4])) and (k not in O or r[0] < O[k][0]): O[k] = r
        out = {f"batch {K}|{o or 'none'}": tell(a, O[K, o]) for K in (64, 16) for o in OPT if (K, o) in O}; json.dump(out, open(OV / f"out/estimate_{a}{sys.argv[4] if len(sys.argv) > 4 else ''}.json", "w"), indent=0)
        for k, v in out.items(): print(a, k, {x: (round(y, 1) if isinstance(y, float) else y) for x, y in v.items() if x != "sel"}, "saving", round(1 - v["time_us"] / out[k.split("|")[0] + "|none"]["time_us"], 3))
