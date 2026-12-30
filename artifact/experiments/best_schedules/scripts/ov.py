""
from over import *
CMD, arch = sys.argv[1], sys.argv[2]; Ns = [int(x) for x in sys.argv[3].split(",")]; F = PB_ / os.environ.get("ROWS", f"out/ov/rows_{arch}.pkl"); DO = tuple(d for d in DS if d > 1)
def one(arg):
    N, K, what = arg; n = net(arch, N); tab = TAB[n.digest]; r = {}
    P = osearch(n, tab, N, K, DO); r["ours"] = [p.rec() for p in P + opolish(n, N, K, P)]
    if what in ("pub", "all"): S1 = osearch(n, tab, N, K, (1,)); r["S1"] = [p.rec() for p in S1]; r["S2"] = s2o(n, N, K)
    if what == "all":
        r["S1 greedy"] = [p.rec() for p in osearch(n, tab, N, K, (1,), "greedy")]; r["S1 layer"] = [p.rec() for p in osearch(n, tab, N, K, (1,), "layer", ones=True)]; r["S2 greedy"] = s2o(n, N, K, "greedy"); r["S2 layer"] = s2o(n, N, K, "layer"); r["ours, greedy partition"] = [p.rec() for p in osearch(n, tab, N, K, DO, "greedy")]; r["ours, one copy, layer by layer"] = [p.rec() for p in osearch(n, tab, N, K, DO, "layer", ones=True)]; q = []; cut = is_cut_at(n, N)
        for m in ("time", "energy", "edp"):
            p = min(S1, key=lambda p: (val(m, p.t, p.e), p.t)) if S1 else None
            for B in ([b for b in srch_bs() if K % b == 0] if p else ()):
                for D in DO:
                    for opt in (("WT", "W") if not cut else ("W",)):
                        if all(c is None or prof(n, a, b, c, D, B)[FX["pk1" if "T" in opt else "pk0"]] <= LIM for a, b, c in p.groups): q.append(OPlan(n, N, K, B, D, p.groups, opt).rec())
        r["ours, published partition"] = q
    return N, K, {k: choose(v) for k, v in r.items()}
if __name__ == "__main__":
    t0 = time.time()
    if CMD == "rows": build(arch, Ns, int(sys.argv[4]), F); print(arch, "rows", round(time.time() - t0), "s", F.stat().st_size >> 20, "MB"); sys.exit()
    TAB = pickle.load(open(F, "rb")); Ks = [int(k) for k in sys.argv[4].split(",")]; out = {}
    with mp.Pool(int(sys.argv[5])) as P:
        for N, K, r in P.imap_unordered(one, [(N, K, sys.argv[7]) for N in sorted(Ns, reverse=True) for K in Ks], chunksize=1): out.setdefault(N, {})[K] = r; print(arch, N, K, {k: (round(v["time"]["t"], 1), round(v["energy"]["e"], 1)) for k, v in r.items() if v}, round(time.time() - t0), "s", flush=True)
    Path(sys.argv[6]).write_text(json.dumps(dict(arch=arch, barrier_ns=TB * 1e3, rows=[dict(N=N, K=out[N]) for N in sorted(out)]), default=float))
