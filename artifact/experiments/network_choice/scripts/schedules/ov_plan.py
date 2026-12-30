""
import sys, os; CMD, A, N_, NW, OD = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; sys.argv = ["x", "none", "64", "1"]
SRC_ = open("records/refinement/concurrent_writes/scripts/refine_over.py").read().split("def climb(arg):")[0].replace("REST.setdefault(A, json.load(open(OV / \"out/rest.json\"))[A])", "REST.setdefault(A, 0.0)").replace("A, K, NW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])", "K = 64").replace("/work/worktrees/tcad-refine-overlap/src", "records/refinement/concurrent_writes/tree_record/src")
exec(SRC_); NCORE = N_; REST = {A: 0.0}; OUT = Path(OD); (OUT / "pool").mkdir(parents=True, exist_ok=True); ENV = os.environ; BS = tuple(map(int, ENV.get("OV_BS", "1,4,8,16").split(","))); KS = tuple(map(int, ENV.get("OV_KS", "1,16,64,128,256").split(","))); MUS = (0.0, .1, .2, .4, .8, 1.6); EW, WATT, WB, TBY = .3479e-3, (5 + .05 * N_ + .25 + 39) * 1e-3, 256, 395
if "STEP_NS" in ENV: STEP, BAR, WR = float(ENV["STEP_NS"]) * 1e-3, float(ENV["BAR_NS"]) * 1e-3, float(ENV["WRITE_NS"]) * 1e-3; WB, TBY = int(STEP / WR + 1e-6), int(STEP / TS + 1e-6)
def net():
    if A not in NETS: NETS[A] = Net(A, cores=N_)
    return NETS[A]
def task(arg):
    ls, cs = arg; n = net(); rows, al = [], []
    for c in cs:
        t = n.tiles(ls, c)
        if t is None or t > NCORE: continue
        for B in BS:
            for D in DS:
                r = fields(n, ls, c, D, B, t)
                if r: rows.append(r); al.append(c)
    return ls, np.array(rows, float).reshape(-1, len(F)), al
def pool():
    cs = {}
    for f in glob.glob(str(OUT / f"s/rewrite_N*_{A}.pkl")) + glob.glob(str(SH / f"out/b40/f/rewrite_N242_{A}.pkl")) + glob.glob(f"records/refinement/network_choice/out/b40/f/rewrite_N242_{A}.pkl"):
        for ls, g in pickle.load(open(f, "rb"))["groups"].items(): cs.setdefault(ls, set()).update(r[4] for rows in g.values() for r in rows)
    n = net(); wl = n.wl
    for i in range(len(wl)):
        for j in range(i + 1, len(wl) + 1):
            ls = wl[i:j]; g = n.group(ls); q = [int(x) for x in g["n"]]
            if g["cells"].sum() / 16384 > NCORE or n.tiles(ls, (1,) * len(q)) is None: break
            if i == 0 and j == len(wl): continue
            area = lambda c: sum(int(x) * y for x, y in zip(g["cells"], c)) / 16384
            cs.setdefault(ls, set()).update(c for T in {-(-x // r) for x in set(q) for r in range(1, min(x, 242) + 1)} for c in [tuple(min(x, -(-x // T)) if l is not None else 1 for x, l in zip(q, g["layer"]))] if area(c) <= NCORE)
    cs.pop(tuple(wl), None)
    T = sorted(((ls, sorted(c)[i::6]) for ls, c in cs.items() for i in range(6) if sorted(c)[i::6]), key=lambda t: -len(t[1]) * len(t[0])); G = {}
    with mp.Pool(NW) as p:
        for ls, r, al in p.imap_unordered(task, T): q = G.setdefault(ls, ([], [])); q[0].append(r); q[1].extend(al)
    for ls, (r, al) in list(G.items()):
        r = np.concatenate(r); keep = []
        for bd in {(x[0], x[1]) for x in r[:, :2]}:
            i = np.flatnonzero((r[:, 0] == bd[0]) & (r[:, 1] == bd[1])); q = r[i][:, [IX["base1"], IX["tiles"], IX["W"], IX["peak1"]]]; q[:, 3] = q[:, 3] > LIM; q = q[:, :4]; o = np.lexsort(q.T[::-1]); f = []
            for z in o:
                if q[z, 3] == 0 and (not f or not (np.array([q[y] for y in f]) <= q[z] + 1e-12).all(1).any()): f.append(z)
            keep += [int(i[z]) for z in f]
        keep.sort()
        if keep: G[ls] = (r[keep], [al[z] for z in keep])
        else: del G[ls]
    pickle.dump(G, open(OUT / f"pool/{A}_N{N_}.pkl", "wb")); print(A, N_, "groups", len(G), "allotments", sum(len(c) for c in cs.values()), "candidates", sum(len(v[1]) for v in G.values()), flush=True)
def timed(sel, B, D, K):
    ""
    n = net(); L = [load_of(n, ls, c, D, B) for ls, c in sel]
    if any(x is None for x in L): return None
    R_ = K // B; one = len(L) < 2; b = OverlapBudget(WB, TBY, R_, NCORE, 32, 4, 4, LIM); _c, W = plan_overlap(L, b) if not one else ((), ()); at = {}; t = 0.0; w_ = sum(z.size for x in L for z in x.tiles); mv = 0
    for w in W:
        if w.beside: at[w.at_load, w.run, w.interval] = at.get((w.at_load, w.run, w.interval), 0) + w.size
        else: t += w.size * WR
    for i, x in enumerate(L):
        s = [p.passes * STEP for p in x.intervals]; t += moved_alone(x.intervals) * TS; mv += sum(p.into + p.out for p in x.intervals)
        for r in range(R_):
            for e, p in enumerate(s): t += max(p, at.get((i, r, e), 0) * WR + moved_beside(x.intervals, R_, r, e) * TS) + BAR
    t = t / K - BAR / B; return t, EW * (w_ / K + mv / B) + 1e-3 * (sum(len(x.intervals) for x in L) - 1) / B + WATT * t
def one(arg):
    global MU
    B, D, K, MU = arg; r = plan((A, B, D, K, "WT"))
    if not r: return None
    sel = tuple((ls, tuple(int(z) for z in POOL[ls][1][i])) for ls, i in r[2]); q = timed(sel, B, D, K); return q and (K, q[0], q[1], B, D, sel)
def keys(n, sel, B, D):
    cop = {int(l): int(r) for ls, c in sel for l, r in zip(n.group(tuple(ls))["layer"], c) if l is not None}
    for l in [n.specs[i].perceptron_index for q in n.own for i in n.by[q]]:
        if l is not None: cop.setdefault(int(l), 1)
    k = dict(layer_replication=True, carry_buffer_bytes=LIM, layer_copies=dict(allocation="group", copies={str(l): cop[l] for l in sorted(cop)}), wavefront_group_ends=[n.levels.index(ls[-1]) for ls, _c in sel][: len(sel) - (0 if n.own else 1)], unshared_layers_share_passes=True, group_serves_batch=True, products_per_barrier=D, max_schedule_passes=131072, write_bytes_beside_pass=WB, transfer_bytes_beside_pass=TBY)
    if B > 1: k["batch_pipeline_slots"] = B
    return k
if __name__ == "__main__":
    if CMD == "pool": pool(); sys.exit()
    POOL = pickle.load(open(OUT / f"pool/{A}_N{N_}.pkl", "rb")); WL = net().wl; best = {}; T = [(B, D, K, m) for K in KS for B in BS if K % B == 0 and (B > 1 or K == 1 or "OV_ALLB" in ENV) for D in DS for m in MUS]
    with mp.Pool(NW) as p:
        for r in p.imap_unordered(one, T, chunksize=4):
            if r: best.setdefault(r[0], {})[r[3:]] = (r[1], r[2])
    J = {}
    for K, v in sorted(best.items()):
        q = sorted((t, e, x) for x, (t, e) in v.items()); t0 = q[0][0]; pick = [z for z in q[:3]] + sorted((z for z in q if z[0] <= 1.015 * t0), key=lambda z: z[1])[:4]; low = 1e9
        for z in q:
            if z[1] < low * .985: pick.append(z); low = z[1]
        for t, e, (B, D, sel) in pick[:16]:
            k = keys(net(), sel, B, D); s = json.dumps(k, sort_keys=True); j = J.setdefault(s, dict(id=f"o_{A}_N{N_}_B{B}_D{D}_{__import__('hashlib').sha256(s.encode()).hexdigest()[:8]}", arch=A, N=N_, B=B, D=D, side="rewrite", keys=k, src=[], at=[])); j["at"].append(K)
        print(A, N_, "batch", K, "plans", len(v), "least time", round(t0, 2), "taken", len(pick), flush=True)
    json.dump(list(J.values()), open(OUT / f"jobs_{A}_N{N_}.json", "w")); print(len(J), "jobs", flush=True)
