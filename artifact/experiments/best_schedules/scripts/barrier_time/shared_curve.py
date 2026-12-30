""
import sys, json, numpy as np; sys.path.insert(0, "records/refinement/barrier_time/scripts"); from sharing import *
A = dict(fill="R10-s128_224_256_256", x1="R18-w100", x07="R18-w071"); F = {"fill": {64: "s_R10-s128_224_256_256_N242_B16", 16: "s_R10-s128_224_256_256_N242_B16", 1: "s_R10-s128_224_256_256_N242_B1"}, "x1": dict.fromkeys((64, 16, 1), "k137"), "x07": dict.fromkeys((64, 16, 1), "k113")}
M = json.load(open(sys.argv[1])); o = dict(what="own what-if, not a price of the toolchain and not a built plan: up to D products per core share one barrier, the 40 KB buffer keeps every value until the interval that reads it ends (strict count). D is chosen per side and point.", ratio_at_nominal_write={}, write_break_even={})
bs = [1, 11, 22, 50, 75, 100, 113, 150, 200, 300, 465, 700, 1000, 1500, 2000]
for K in (64, 16, 1):
    for a in ("x1", "x07"):
        for mode in ("fixed", "best"):
            ids = lambda s: {F[s][K]} if mode == "fixed" else None; f = {b: best(A["fill"], K, b, W0, True, ids("fill")) for b in bs}; k = f"{a}|batch {K}|{mode}"
            o["ratio_at_nominal_write"][k] = [[b, round(best(A[a], K, b, W0, True, ids(a))[0] / f[b][0], 5)] for b in bs]; cur = []
            for b in bs:
                r = lambda w: best(A[a], K, b, w, True, ids(a))[0] - f[b][0]
                if r(TS) > 0: cur.append([b, None]); continue
                lo, hi = TS, 1e4
                for _ in range(40): mid = (lo * hi) ** .5; lo, hi = (mid, hi) if r(mid) < 0 else (lo, mid)
                cur.append([b, round((lo * hi) ** .5, 5)])
            o["write_break_even"][k] = cur; print(k, [x for x in o["ratio_at_nominal_write"][k] if x[0] in (1, 22, 100, 465, 2000)], [x for x in cur if x[0] in (1, 100, 465, 2000)])
M["shared_barrier"] = o; json.dump(M, open(sys.argv[1], "w"), separators=(",", ":"))
