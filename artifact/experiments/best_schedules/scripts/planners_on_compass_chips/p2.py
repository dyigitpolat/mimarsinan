""
from p2lib import *
from mimarsinan.search.problems.partition.genetic import GeneticSearch
S = "records/revision/throughput/f4/out/run/rows/"; O = PB_ / "out/p2"; O.mkdir(parents=True, exist_ok=True); srch.BS = pick2.BS = BS = (1, 2, 4, 8, 16, 64)
if __name__ == "__main__" and sys.argv[1] == "search":

    chip, seed, eff, NW = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); N = CHIPS[chip]; n = bench_net(N); srch.net = pick2.net = lambda a, N_: n; t0 = time.time(); pool = Pool(); ev = 0; F = O / f"pool_{chip}_{seed}.pkl"
    if len(sys.argv) > 6: pool.r = pickle.load(open(sys.argv[6], "rb"))
    with mp.Pool(NW) as P:
        if not pool.r:
            T = [(n.arch, N, a, b, N) for a in range(n.nl) for b in range(a + 1, n.nl + 1) if n.seg[a] == n.seg[b - 1] and n.tiles(a, b, None) <= N]
            for a, b, rows, c, w in P.imap_unordered(phase_a, sorted(T, key=lambda x: x[2] - x[3]), chunksize=1): pool.add(a, b, rows); ev += c
        print(chip, "groups", len(pool.r), "counts", ev, "wall", round(time.time() - t0), flush=True); done = set()
        for r_ in range(4):
            tasks = []
            for K in (64, 16, 1):
                vals = []
                for B in [b for b in BS if K % b == 0]:
                    for D in DS:
                        t = table(n, pool, N, B, D, K, 0.0); r = t and dp(t, n.nl)
                        if r: vals.append((r[0], B, D, t, r))
                vals.sort(key=lambda v: v[:3]); print(" round", r_, "batch", K, [(round(v[0], 2), v[1], v[2]) for v in vals[:3]], flush=True)
                for v, B, D, t, r in vals[:4]:
                    f, g = r[2], r[3]
                    for a, b in [ab for _v, ab in sorted((f[a] + x[0] + g[b], (a, b)) for (a, b), x in t.items() if f[a] + x[0] + g[b] <= 1.1 * v)][:40]:
                        key = (a, b, B, D, K)
                        if key in done or not any(c > 1 for c in n.group(a, b)["cap"]): continue
                        done.add(key); R, cs = pool.get(n, a, b, B, D); j = np.where(R[:, 3] <= N, R[:, 0] / B * TC + R[:, 1] / B * TB + R[:, 2] / K * W0, np.inf); tasks.append((n.arch, N, a, b, B, D, K, 0.0, False, [cs[i] for i in np.argsort(j)[:4] if np.isfinite(j[i])], int(800 * eff), seed))
            if not tasks: break
            for x, (rows, c, w) in zip(tasks, P.imap(local, tasks, chunksize=2)): pool.add(x[2], x[3], rows); ev += c
    pickle.dump(pool.r, open(F, "wb")); print(chip, "done, counts", ev, "wall", round(time.time() - t0), flush=True)
def cost(n, G, N, K, B, D, stay=(), load=None):
    Q = I = 0; w = kept = 0.0; pk = 0
    for a, b, c in G: g = n.group(a, b); p, e, k = n.run(a, b, c, D, B); Q += p; I += e; pk = max(pk, k); kept += n.kept(a, b, D); w += sum(float(x) * r for x, r, nm in zip(g["bytes1"], c, g["names"]) if nm not in stay)
    if sum(n.tiles(a, b, c) for a, b, c in G) <= N: w = 0.0
    return rate(n, K, B, D, Q, I, w, kept, load), pk, Q / B, (I - 5) / B, w / K, kept
def decl(n, G, B, D, ext, stay=()):
    cop = {str(nm): int(r) for a, b, c in G for nm, r in zip(n.group(a, b)["names"], c) if nm is not None}; k = dict(layer_replication=True, layer_copies=dict(allocation="group", copies=cop, **(dict(stationary=sorted(stay)) if stay else {})), wavefront_group_ends=[b - 1 for a, b, _c in G if b < n.nl and n.seg[b - 1] == n.seg[b]])
    if B > 1: k["batch_pipeline_slots"] = B
    if ext: k.update(unshared_layers_share_passes=True, group_serves_batch=True)
    if D > 1: k["products_per_barrier"] = D
    return k
if __name__ == "__main__" and sys.argv[1] == "select":
    n = bench_net(256); srch.net = pick2.net = lambda a, N_: n; J_ = []; out = {}
    for chip in "ML":
        N = CHIPS[chip]; pools = {}
        for f in sorted(O.glob(f"pool_{chip}_*.pkl")): pools[f.stem.split("_")[2]] = pickle.load(open(f, "rb"))
        allp = Pool()
        for r in pools.values():
            for ab, q in r.items(): allp.add(*ab, [(B, D, c, *v) for (B, D), h in q.items() for c, v in h.items()])
        for K in (1, 16, 64):
            cell = out[f"{chip}|{K}"] = {}; stored = json.load(open(f"{S}plan_r18_{chip}_{K}.json"))["planners"]
            def put(name, G, B, D, ext, stay=(), **more):
                t, pk, p, i, w, kept = cost(n, G, N, K, B, D, stay, load=K if ext or B in (1, K) else B); cell[name] = dict(model_us=t, B=B, D=D, passes=p, barriers=i, load_B=w, kept_B=kept, peak_B=pk, groups=[(a, b, c) for a, b, c in G], stay=sorted(stay), **more); J_.append(dict(id=f"{chip}_{K}_{name}", chip=chip, K=K, slots=B, keys=decl(n, G, B, D, ext, stay)))
            for nm in ("layerwise", "greedy", "genetic", "stationary"):
                q = stored[nm]; ends = q["ends"]; cp = q["declaration"]["layer_copies"]["copies"]; cut = [0] + [i + 1 for i in range(n.nl) if i in ends or i == n.nl - 1 or n.seg[i] != n.seg[i + 1]]; G = [(a, b, tuple(min(c, int(cp.get(str(m), 1))) for m, c in zip(n.group(a, b)["names"], n.group(a, b)["cap"]))) for a, b in zip(cut, cut[1:])]; st = tuple(q["stationary"])
                put(nm + "_pub", G, K, 1, False, st)
                best = min(((cost(n, G, N, K, B, D, st), B, D) for B in BS if K % B == 0 for D in DS), key=lambda v: (v[0][0] if v[0][1] <= 1 << 20 else 1e9, v[1], v[2])); put(nm + "_pub_ext", G, best[1], best[2], True, st)

            T = {(B, D): table(n, allp, N, B, D, K, 0.0, rule=True) for B in BS if K % B == 0 for D in DS}; cuts = []
            for sg in dict.fromkeys(n.seg): ls = [i for i in range(n.nl) if n.seg[i] == sg]; cuts.append((ls[0], ls[-1] + 1))
            low = sorted((r[0], bd) for bd, t in T.items() if t and (r := dp(t, n.nl))); got = []
            for v, bd in low[:4]:
                t = T[bd]
                class Sp:
                    def span(s, u, a, b): return True if (cuts[u][0] + a, cuts[u][0] + b) in t else None
                    def best(s, u, a, b): x = t.get((cuts[u][0] + a, cuts[u][0] + b)); return None if x is None else (x[0], 0)
                for sd in range(8):
                    q = GeneticSearch(Sp(), [(u, b - a) for u, (a, b) in enumerate(cuts)], seed=sd).run(); G = [(cuts[u][0] + x, cuts[u][0] + y) for u in sorted(q) for x, y in zip(q[u], q[u][1:])]; got.append((sum(t[g][0] for g in G), bd, G, sd))
            v, bd, G, sd = min(got); put("MimarSinan with COMPASS's search", [(a, b, T[bd][a, b][1]) for a, b in G], *bd, True, exact_same_rule_us=low[0][0], seeds_us=[g[0] for g in got if g[1] == bd])
            gr = [];
            for bd, t in T.items():
                if not t: continue
                G = []; a = 0
                while a < n.nl:
                    b = a + 1
                    while b < n.nl and n.seg[b] == n.seg[a] and n.tiles(a, b + 1, None) <= N: b += 1
                    G.append((a, b)); a = b
                if all(g in t for g in G): gr.append((sum(t[g][0] for g in G), bd, G))
            v, bd, G = min(gr); put("MimarSinan with the greedy partition", [(a, b, T[bd][a, b][1]) for a, b in G], *bd, True); lw = min((sum(t[a, a + 1][0] for a in range(n.nl)), bd) for bd, t in T.items() if t and all((a, a + 1) in t for a in range(n.nl))); put("MimarSinan layer by layer", [(a, a + 1, T[lw[1]][a, a + 1][1]) for a in range(n.nl)], *lw[1], True)

            got = []
            for v, bd in sorted((r[0], bd) for bd, t in T.items() if t and bd[1] == 1 and (r := dp(t, n.nl)))[:3]:
                t = T[bd]
                class Sq:
                    def span(s, u, a, b): return True if (cuts[u][0] + a, cuts[u][0] + b) in t else None
                    def best(s, u, a, b): x = t.get((cuts[u][0] + a, cuts[u][0] + b)); return None if x is None else (x[0], 0)
                for sd in range(8): q = GeneticSearch(Sq(), [(u, b - a) for u, (a, b) in enumerate(cuts)], seed=sd).run(); G = [(cuts[u][0] + x, cuts[u][0] + y) for u in sorted(q) for x, y in zip(q[u], q[u][1:])]; got.append((sum(t[g][0] for g in G), bd, G, sd))
            v, bd, G, sd = min(got); put("published S1", [(a, b, T[bd][a, b][1]) for a, b in G], *bd, True)
            z = pick2.s2(n, N, K, mus=(0.0,))["time"]; cell["published S2 (estimate)"] = dict(model_us=z["t"] - n.lane_us(N) - LINK, passes=z["passes"], barriers=z["barriers"], kept_B=z["kept_B"], loads=z["loads"], groups=z["groups"])

            for tag, pr in [(s, None) for s in pools] + [("all", allp)]:
                if pr is None: pr = Pool(); pr.r = pools[tag]
                vals = sorted((r[0], bd, r[1]) for bd in T if (t := table(n, pr, N, *bd, K, 0.0)) and (r := dp(t, n.nl))); c = []
                for v, bd, G in vals[:3]:
                    t = table(n, pr, N, *bd, K, 0.0); G = [(a, b, t[a, b][1]) for a, b in G]; c.append((cost(n, G, N, K, *bd)[0], bd, G, ()))
                for v, bd, _G in vals[:6]:
                    for p in stationary(n, pr, N, K, *bd, 0.0, steps=48): c.append((cost(n, p.groups, N, K, *bd, p.stay)[0], bd, p.groups, p.stay))
                c.sort(key=lambda x: (x[0], x[1])); cell[f"ours_model_{tag}"] = c[0][0]
                if tag == "all":
                    for i, x in enumerate(c[:3]): put(f"ours_ext{i or ''}", x[2], *x[1], True, x[3])
                    ns = min((x for x in c if not x[3]), key=lambda x: x[0]); put("ours_ext_nostay", ns[2], *ns[1], True)
            print(chip, K, {k: round(float(v["model_us"]), 2) if isinstance(v, dict) else round(v, 2) for k, v in cell.items()}, flush=True)
    (O / "select.json").write_text(json.dumps(out, default=float)); (O / "jobs.json").write_text(json.dumps(J_)); print(len(J_), "plans to price")
