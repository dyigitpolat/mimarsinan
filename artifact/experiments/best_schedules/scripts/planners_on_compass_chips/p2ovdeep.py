""
import p2o
from p2o import *
CH, NW = sys.argv[1], int(sys.argv[2]); N = CHIPS[CH]; src = open(PB_ / "scripts/ovdeep.py").read(); out = {}; J_ = []; _f = {}; t0 = time.time()
if __name__ == "__main__":
    with mp.Pool(NW) as P: TAB = {(a, b): o for a, b, o in P.imap_unordered(rows1, sorted([(a, b, N) for a in range(n.nl) for b in range(a + 1, n.nl + 1) if n.seg[a] == n.seg[b - 1] and n.tiles(a, b, None) <= N], key=lambda x: x[0] - x[1]), chunksize=1)}
    K = 64; BB = list(BSS); exec(src[src.index("def fam("):src.index("if __name__")])
    for K in (1, 16, 64):
        BB = [b for b in BSS if K % b == 0]; R = {False: [], True: []}
        with mp.Pool(NW) as P:
            for pub, r in P.imap_unordered(dp_job, [(p, w) for p in (False, True) for w in ((1.0, 0.0), (1.0, 1e-7), (1.0, .05))], chunksize=1): R[pub] += r
        S = {}
        for p in R:
            for x in sorted(R[p], key=lambda x: x[4]["t"])[:8]: S[p, json.dumps(x[4]["keys"], sort_keys=True)] = (list(x[0]), x[1], x[2], x[3], "time", p)
        with mp.Pool(NW) as P: C = P.map(climb, list(S.values()), chunksize=1)
        o = {p: sorted([x[4] for x in R[p]] + [r for q, r in C if q == p], key=lambda x: x["t"])[:4] for p in R}; z = min(s2deep(), key=lambda x: x["t"]); out[str(K)] = dict(ours=o[False], S1=o[True], S2=[z]); J_ += [dict(id=f"{CH}_{K}_deep{i or ''}", chip=CH, K=K, slots=x["B"], keys=x["keys"]) for i, x in enumerate(o[False][:2])]
        print(CH, K, {k: (round(1e6 / v[0]["t"], 1), v[0].get("B"), v[0].get("D"), v[0].get("opt")) for k, v in out[str(K)].items()}, round(time.time() - t0), "s", flush=True)
    (PB_ / f"out/ov/p2deep_{CH}.json").write_text(json.dumps(out, default=float)); (PB_ / f"out/ov/p2_jobs_deep_{CH}.json").write_text(json.dumps(J_))
