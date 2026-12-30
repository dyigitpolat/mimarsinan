""
from pick2 import *
import glob
ARG = sys.argv[1:]; arch = ARG[0]; Ks = [int(x) for x in (ARG[5] if len(ARG) > 5 else "64,1").split(",")]; WHAT = ARG[6] if len(ARG) > 6 else "all"; PO = {}
def merged(globs):
    out = {}
    for f in sorted({f for g in globs.split() for f in glob.glob(g)}):
        d = pickle.load(open(f, "rb"))
        for dg, r in d["pools"].items():
            p = out.setdefault(dg, Pool())
            for ab, q in r.items(): p.add(*ab, [(B, D, c, *v) for (B, D), h in q.items() for c, v in h.items()])
    return out
def top(plans, k=3):
    ""
    o = {}
    for m in METRICS:
        seen, L_ = set(), []
        for p in sorted(plans, key=lambda p: (val(m, p.t, p.e), p.t)):
            key = json.dumps(p.keys(), sort_keys=True)
            if key in seen: continue
            seen.add(key); L_.append(p.rec())
            if len(L_) == k: break
        o[m] = L_
    return o
def one(N):
    n = net(arch, N); pool = PO.get(n.digest); r = dict(N=N, area=area(N), K={})
    if pool is None: return r
    for K in Ks:
        st = []; pl = ours(n, pool, N, K); q = r["K"][str(K)] = {"ours|ext": top(pl), "one load|ext": top([p for p in pl if p.once], 1)}
        if WHAT in ("all", "pub"):
            q["exact partition|lit"] = top(ours(n, pool, N, K, ext="lit", stay=False, rule=True), 1); q["S2"] = s2(n, N, K)
            for part in ("greedy", "layer"): q["S2 " + part] = s2(n, N, K, part)
        if WHAT == "all":
            q["ours, no layer stays|ext"] = top(ours(n, pool, N, K, stay=False), 1); q["ours|old"] = top(ours(n, pool, N, K, ext="old", stay=False), 1)
            for name in ("layer", "greedy", "compass"):
                for ext in ("old", "lit", "ext"): q[f"{name}|{ext}"] = top(baseline(n, pool, N, K, name, ext, stats=st), 1)
            q["search"] = st
    pool.arr.clear(); return r
if __name__ == "__main__":
    PO = merged(ARG[1]); Ns = [int(x) for x in open(ARG[2]).read().split(",")]; t0 = time.time()
    with mp.Pool(int(ARG[3])) as P: R = sorted(P.imap_unordered(one, sorted(Ns, reverse=True), chunksize=1), key=lambda r: r["N"])
    Path(ARG[4]).write_text(json.dumps(dict(arch=arch, pools=ARG[1], barrier_ns=TB * 1e3, rows=R), default=float)); print(arch, len(R), "core counts, wall", round(time.time() - t0))
