""
from pick2 import *
from mimarsinan.mapping.support.overlap import OverlapBudget, Load, Interval, Tile, plan_overlap, moved_beside
from mimarsinan.mapping.layout.layout_packer import pack_layout
OL = ctypes.CDLL(str(PB_ / "scripts/liboprof.so")); DP_ = ctypes.POINTER(ctypes.c_double); WBY, TBY = 256, 395; WR = W0; CAPI = 1 << 17
FLD = ("P", "E", "tiles", "W", "IN", "OUT", "base1", "once1", "slack0", "slack1", "hd0", "hd1", "hf0", "hf1", "pk0", "pk1"); FX = {k: i for i, k in enumerate(FLD)}; BUFS = [np.zeros(CAPI, I32) for _ in range(3)]
def prof(n, a, b, c, D, B, full=False):
    g = n.group(a, b); nk = len(g["n"]); cp = np.array([c[x] for x in g["lk"]], I32)
    if "kroom" not in g: g["kroom"] = np.array([n.kc.setdefault(("one", t), _t1(n, t)) * 8192.0 for t in g["tpl"]])
    by = g["kcells"] * cp / 2.0; room = g["kroom"] * cp; F, L_ = np.zeros(nk, I32), np.zeros(nk, I32); FC, LC = np.zeros(int(cp.sum()), I32), np.zeros(int(cp.sum()), I32); o = (ctypes.c_double * 14)()
    if OL.oprof(len(g["m"]), ip(g["key"]), ip(g["pp"]), ip(g["pi"]), nk, ip(cp), D, B, ip(g["w"]), ip(g["ext"]), g["nx"], ip(g["xp"]), ip(g["xi"]), ip(g["wx"]), by.ctypes.data_as(DP_), room.ctypes.data_as(DP_), ctypes.c_double(TC), ctypes.c_double(WR), ctypes.c_double(TS), CAPI, ip(BUFS[0]), ip(BUFS[1]), ip(BUFS[2]), ip(F), ip(L_), ip(FC), ip(LC), o): return None
    r = (o[0], o[1], n.tiles(a, b, c), float((g["bytes1"] * np.array(c)).sum()), o[4], o[5], o[6], o[7], o[8], o[9], o[10], o[11], o[12], o[13], o[2] / 2, o[3] / 2)
    if not full: return r
    e = int(o[1]); return r, [BUFS[j][:e].copy() for j in range(3)], FC, LC
def _t1(n, t):
    from mimarsinan.mapping.support.resident_copies import _tiles
    return _tiles([n.specs[t]], BIG, True, True)
def rows_task(arg):
    arch, N0, a, b, Nmax, Bs, Ds = arg; n = net(arch, N0); out = {}
    if a + 1 == b and n.level_tiles[a] > Nmax: return a, b, [], out
    fam = family(n, a, b, Nmax)
    for B in Bs:
        for D in Ds:
            r = [prof(n, a, b, c, D, B) for c in fam]; ok = [i for i, x in enumerate(r) if x is not None and x[FX["pk0"]] <= srch_lim()]
            if ok: out[B, D] = (np.array([r[i] for i in ok]), [fam[i] for i in ok])
    return a, b, fam, out
def srch_lim(): import srch; return srch.LIM
def build(arch, Ns, NW, F, Bs=BS, Ds=(1,) + tuple(d for d in DS if d > 1)):
    ""
    m = json.loads((PB_ / f"out/struct/{arch}.json").read_text()); cls = {}; out = {}
    for N in Ns: cls.setdefault(m[str(N)], []).append(N)
    with mp.Pool(NW) as P:
        for dg, gn in cls.items():
            N0, Nx = gn[0], max(gn); n = net(arch, N0); T = []
            for a in range(n.nl):
                if n.level_tiles[a] > Nx: continue
                for b in range(a + 1, n.nl + 1):
                    if n.level_tiles[b - 1] > Nx or n.seg[b - 1] != n.seg[a] or n.tiles(a, b, None) > Nx: break
                    T.append((arch, N0, a, b, Nx, Bs, Ds))
            out[dg] = {(a, b): o for a, b, _f, o in P.imap_unordered(rows_task, sorted(T, key=lambda x: x[2] - x[3]), chunksize=1)}
    F.parent.mkdir(parents=True, exist_ok=True); pickle.dump(out, open(F, "wb")); return out
_pk = {}
def cores_of(n, a, b, c):
    ""
    k = (n.arch, n.digest, a, b, c)
    if k not in _pk:
        g = n.group(a, b); cp = [c[x] for x in g["lk"]]; tpl = layout_specs(n.specs, g["tpl"], cp); own = list(range(sum(cp))); q = pack_layout(softcores=tpl, core_types=BIG, allow_neuron_splitting=True, allow_coalescing=True, collect_placements=True); held, port, out = {}, {}, []
        for o, core in q.placements: held.setdefault(int(core), set()).add(own[int(o)]); port[int(core)] = port.get(int(core), 0) + int(tpl[int(o)].operand_axons)
        for i, x in enumerate(q.used_core_snapshots):
            left = int(x.used_axons) - port.get(i, 0)
            for m in x.component_axons or (x.axons_per_core,): r = min(int(m), left); left -= r; out.append((tuple(held[i]), r * int(x.used_neurons) / 2))
        if len(_pk) > 4000: _pk.clear()
        _pk[k] = out
    return _pk[k]
def loads_of(n, N, groups, B, D, opt):
    ""
    L_ = []; one = 1.0
    if D == 1 and "T" in opt: tot_i = sum(n.group(a, b)["into"] for a, b, c in groups if c is not None); tot_o = sum(n.group(a, b)["out"] for a, b, _c in groups) - sum(n.group(a, b)["into"] for a, b, c in groups if c is None); one = min(1.0, max(0.0, tot_o) / tot_i) if tot_i else 1.0
    for a, b, c in groups:
        if c is not None:
            _r, (P, I, O), F, La = prof(n, a, b, c, D, B, full=True); I = I * one; L_.append(Load(tuple(Interval(int(p), int(i + 1) // 2 if "T" in opt else 0, int(o + 1) // 2 if "T" in opt else 0) for p, i, o in zip(P, I, O)), tuple(Tile(round(z), int(min(F[i] for i in ks)), int(max(La[i] for i in ks))) for ks, z in cores_of(n, a, b, c)))); continue
        g = n.group(a, b); byn = {}; runs = []
        for j, q in enumerate(g["n"]): byn.setdefault(int(q), []).append(j)
        for q, js in byn.items():
            cur = []
            for j in js:
                if cur and sum(_t1(n, g["tpl"][x]) for x in cur + [j]) > N: runs.append((q, cur)); cur = []
                cur.append(j)
            runs.append((q, cur))
        ne = sum(-(-q * B // D) for q, _js in runs); mv = (g["into"] + g["out"]) * B / ne if "T" in opt else 0.0
        for q, js in runs: e = -(-q * B // D); L_.append(Load(tuple(Interval(min(D, q * B - D * i), int(mv), 0) for i in range(e)), tuple(Tile(round(z), 0, e - 1) for j in js for _ks, z in _one(n, g["tpl"][j]))))
    return L_
def _one(n, t):
    k = ("t", n.arch, n.digest, t)
    if k not in _pk:
        s = n.specs[t]; q = pack_layout(softcores=[s], core_types=BIG, allow_neuron_splitting=True, allow_coalescing=True); out = []
        for x in q.used_core_snapshots:
            left = int(x.used_axons) - int(s.operand_axons)
            for m in x.component_axons or (x.axons_per_core,): r = min(int(m), left); left -= r; out.append(((0,), r * int(x.used_neurons) / 2))
        _pk[k] = out
    return _pk[k]
class OPlan(Plan):
    ""
    def __init__(s, n, N, K, B, D, groups, opt, pub=False):
        super().__init__(n, N, K, B, D, groups, ext="ext"); s.opt = opt; s.pub = pub
        if s.resident or not opt: return
        R = K // B; L_ = loads_of(n, N, groups, B, D, opt); W_ = plan_overlap(L_, OverlapBudget(WBY if "W" in opt else None, TBY if "T" in opt else None, R, N, 32, 4, 4, LIM))[1] if "W" in opt else (); at = {}; t = 0.0
        for w in W_:
            if w.beside: q = (w.at_load, w.run, w.interval); at[q] = at.get(q, 0) + w.size
            else: t += w.size * WR
        if "W" not in opt: t += sum(z.size for x in L_ for z in x.tiles) * WR
        for i, x in enumerate(L_):
            P_, I_, O_ = (np.array([getattr(v, k) for v in x.intervals], float) for k in ("passes", "into", "out")); st = P_ * TC; e = len(st); nx, pv = np.roll(I_, -1), np.roll(O_, 1); t += (I_[0] + O_[-1]) * TS
            for r in {0, R - 1, 1 if R > 2 else 0}:
                m = nx.copy(); q = pv.copy()
                if r == R - 1: m[-1] = 0.0
                if r == 0: q[0] = 0.0
                mv = (m + q) * TS; mult = R - 2 if 0 < r < R - 1 else 1; t += mult * np.maximum(st, mv).sum()
            t += R * e * TB
            for (l, r, j), z in ((k_, v) for k_, v in at.items() if k_[0] == i): m = ((nx[j] if j + 1 < e or r + 1 < R else 0) + (pv[j] if j or r else 0)) * TS; t += max(st[j], m + z * WR) - max(st[j], m)
        kept = 0.0 if "T" in opt else s.kept
        s.t0, s.t = s.t, t / K - n.nseg * TB / B + kept * TS + n.rest(N); s.e += watts(N, not s.once) * (s.t - s.t0)
    def keys(s):
        k = super().keys()
        if s.resident or not s.opt: return k
        if "W" in s.opt: k["write_bytes_beside_pass"] = WBY
        if "T" in s.opt: k["transfer_bytes_beside_pass"] = TBY
        k["max_schedule_passes"] = 131072; return k
    def rec(s): return {**super().rec(), "opt": s.opt}
WTS = ((1.0, 0.0), (1.0, .1), (1.0, .2), (1.0, .4), (1.0, .8), (1.0, 2.0), (0.0, 1.0)); TOL = .005
def is_cut_at(n, N): return any(t > N for t in n.level_tiles)
def group_ok(n, N, part):
    ""
    if part == "any": return lambda a, b: True
    if part == "layer": return lambda a, b: b - a == 1
    G = set(); a = 0
    while a < n.nl:
        b = a + 1
        while n.level_tiles[a] <= N and b < n.nl and n.level_tiles[b] <= N and n.seg[b] == n.seg[a] and n.tiles(a, b + 1, None) <= N: b += 1
        G.add((a, b)); a = b
    return lambda a, b: (a, b) in G
def odp(n, tab, N, K, B, D, opt, wt, allow, ones=False, keep=120, lim=None):
    ""
    lim = lim or LIM; R = K // B; ct, ce = wt; cw = ct + ce * watts(N); w, tr = "W" in opt, "T" in opt; S = {0: None}; st = {0: [dict(V=np.zeros(1), free=np.zeros(1), slack=np.zeros(1), hd=np.zeros(1), id=[None])]}; back = {}
    for b in range(1, n.nl + 1):
        got = []
        for a in range(b - 1, -1, -1):
            if a not in st: continue
            if not allow(a, b): continue
            g = n.group(a, b)
            if n.level_tiles[a] > N:
                if b - a > 1: continue
                f = fixed(n, a, N, D, B)
                if f is None: continue
                p, e, _pk, _r, W_, into = f; kept = n.kept(a, b, D, into); base = max(p * TC, kept * B * TS) if tr else p * TC + kept * B * TS; q = dict(t=np.array([1.0]), E=np.array([float(e)]), base=np.array([R * base]), W=np.array([W_]), mv=np.array([kept * B]), slack=np.zeros(1), hd=np.zeros(1), hf=np.zeros(1), tl=np.array([float(N)])); cs = [None]
            else:
                x = tab.get((a, b), {}).get((B, D))
                if x is None: continue
                r, cs0 = x; m = (r[:, FX["tiles"]] <= N) & (r[:, FX["pk1" if tr else "pk0"]] <= lim)
                if ones: m &= np.array([max(c) == 1 for c in cs0])
                i = np.flatnonzero(m)
                if not len(i): continue
                r = r[i]; cs = [cs0[z] for z in i]; v = lambda k: r[:, FX[k]]; mv = (v("IN") + v("OUT")) if D > 1 else 2 * v("OUT"); j = "1" if tr else "0"
                q = dict(E=v("E"), base=R * (v("base1") if tr else v("P") * TC + mv * TS) + (v("once1") if tr else 0), W=v("W"), mv=mv, slack=R * v("slack" + j) / WR * w, hd=v("hd" + j) * w, hf=v("hf" + j) * w, tl=v("tiles"))
            own = cw * (q["base"] + R * q["E"] * TB) + ce * (R * q["E"] * ESYNC + R * q["mv"] * EKEPT + K * g["buf"] * EBUF + q["W"] * EW); s = st[a][0]; early = q["W"][None] * np.minimum(1, s["free"][:, None] / np.maximum(q["tl"], 1)[None]) * w; h = np.minimum(np.minimum(early + s["hd"][:, None], s["slack"][:, None]), q["W"][None]); h = np.minimum(h + q["hf"][None], q["W"][None])
            c = s["V"][:, None] + (q["W"][None] - h) * WR * cw; m = c.argmin(0); V = c[m, np.arange(c.shape[1])] + own; ids = [(a, b, z) for z in range(len(V))]
            for z, y in zip(ids, m): back[z] = (s["id"][y], cs[z[2]])
            got.append(dict(V=V, free=(N - q["tl"]) * w, slack=q["slack"], hd=q["hd"], id=ids))
        if got:
            z = {k: np.concatenate([x[k] for x in got]) for k in ("V", "free", "slack", "hd")}; ids = [i for x in got for i in x["id"]]; o = np.argsort(z["V"], kind="stable"); sel, fr = [], -1.0
            for y in o:
                if len(sel) < keep or z["free"][y] > fr: sel.append(y)
                fr = max(fr, z["free"][y])
            st[b] = [{**{k: v[sel] for k, v in z.items()}, "id": [ids[y] for y in sel]}]
    if n.nl not in st: return None
    f = st[n.nl][0]; y = int(np.argmin(f["V"])); z = f["id"][y]; G = []
    while z is not None: p, c = back[z]; G.append((z[0], z[1], c)); z = p
    return float(f["V"][y]) / K, G[::-1]
def osearch(n, tab, N, K, Ds, part="any", ones=False, top=6, opts=None, Bs=None, wts=WTS):
    ""
    allow = group_ok(n, N, part); cut = is_cut_at(n, N); out = []; seen = set()
    for wt in wts:
        L_ = []
        for opt in (opts or (("WT", "W", "T") if not cut or Ds == (1,) else ("W",))):
            for B in (Bs or [x for x in srch_bs() if K % x == 0]):
                for D in Ds:
                    r = odp(n, tab, N, K, B, D, opt, wt, allow, ones)
                    if r: L_.append((r[0], opt, B, D, r[1]))
        for _v, opt, B, D, G in sorted(L_, key=lambda x: x[:4])[:top]:
            k = (opt, B, D, tuple(G))
            if k not in seen: seen.add(k); out.append(OPlan(n, N, K, B, D, G, opt))
    return out
def srch_bs(): import srch; return srch.BS
def opolish(n, N, K, plans, k=3):
    ""
    out = []; seen = set()
    for m in METRICS:
        for p in sorted(plans, key=lambda p: (val(m, p.t, p.e), p.t))[:k]:
            q = (p.opt, p.B, tuple(p.groups))
            if q in seen or p.D < 2: continue
            seen.add(q)
            for D in range(max(2, p.D - 4), p.D + 5):
                if D in DS or any(c is not None and prof(n, a, b, c, D, p.B)[FX["pk1" if "T" in p.opt else "pk0"]] > LIM for a, b, c in p.groups): continue
                out.append(OPlan(n, N, K, p.B, D, p.groups, p.opt))
    return out
def s2o(n, N, K, part="any", mus=MUS):
    ""
    s2(n, N, K, part, mus=(0.0,)); T = list(s2.__defaults__[2].values())[0] if isinstance(s2.__defaults__[2], dict) and s2.__defaults__[2] and isinstance(next(iter(s2.__defaults__[2].values())), dict) else [d for d in s2.__defaults__ if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict)][0]; T = next(iter(T.values())) if (n.arch, n.digest, N, K) in T else T
    wt = watts(N); lane = n.rest(N) - (n.nseg - 1) * 0.0; e0 = n.base_energy(); allow = group_ok(n, N, part); U = {}
    for ab, rows in T.items():
        if not allow(*ab): continue
        U[ab] = [(r[3] * TC, r[4] * TB, r[6] * TS, r[5] / K * W0, r) for r in rows if part != "layer" or r[2] is None or max(r[2]) == 1]
    plans = []
    def total(G, dram=True, once=False):
        comp, bar, tr, w = (sum(x[i] for _a, _b, x in G) for i in range(4)); w = 0 if once else w; busy = sum(max(x[0], x[2]) for _a, _b, x in G); slack = sum(max(0.0, x[0] - x[2]) for _a, _b, x in G); t = bar + busy + max(0.0, w - slack) + lane; e = e0 + sum(x[4][1] for _a, _b, x in G) - (sum(x[4][5] for _a, _b, x in G) / K * EW if once else 0) + watts(N, dram) * t; return t, e
    for mu in mus:
        tt = {ab: min((J(mu, x[1] + max(x[0], x[2] + x[3]), x[4][1] + wt * (x[1] + max(x[0], x[2] + x[3]))), i) for i, x in enumerate(rows)) for ab, rows in U.items() if rows}; r = dp(tt, n.nl)
        if r: G = [(a, b, U[a, b][tt[a, b][1]]) for a, b in r[1]]; plans.append((*total(G), G, True))
    for x in U.get((0, n.nl), []): dram = x[4][6] > 0; plans.append((*total([(0, n.nl, x)], dram, True), [(0, n.nl, x)], dram))
    return [dict(t=float(p[0]), e=float(p[1]), groups=[(a, b, x[4][2]) for a, b, x in p[2]], passes=float(sum(x[4][3] for _a, _b, x in p[2])), barriers=float(sum(x[4][4] for _a, _b, x in p[2])), kept_B=float(sum(x[4][6] for _a, _b, x in p[2])), loads=len(p[2]), opt="WT") for p in plans]
def choose(R):
    ""
    if not R: return {}
    lt = min(R, key=lambda r: (r["t"], r["e"])); return dict(time=min((r for r in R if r["t"] <= (1 + TOL) * lt["t"]), key=lambda r: (r["e"], r["t"])), strict=lt, energy=min(R, key=lambda r: (r["e"], r["t"])), edp=min(R, key=lambda r: (r["t"] * r["e"], r["t"])))
