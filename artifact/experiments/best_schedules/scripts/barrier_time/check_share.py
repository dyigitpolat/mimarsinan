""
import sys; sys.argv = sys.argv[:1]; from share import *
for i, d in (("s_R10-s128_224_256_256_N242_B16", 16), ("s_R10-s128_224_256_256_N242_B16", 12), ("k137", 4), ("k113", 8)):
    j = J[i]; B = j["B"]; n = NETS.setdefault((j["arch"], j["N"]), Net(j["arch"])); cop = {int(a): int(b) for a, b in j["keys"]["layer_copies"]["copies"].items()}; bad = 0; bar = pas = 0; edges = 0
    for w, ls in groups(n, j["keys"]):
        if not w: bar += 1; pas += B; continue
        g = n.group(ls); c = [min(cop.get(int(l), 1) if l is not None else 1, int(m)) for l, m in zip(g["layer"], g["n"])]; E, t, la = wave(g, np.array(c, np.int32) * d, B); nn = len(g["m"]); used = {}
        for b in range(B):
            for x in range(nn):
                T = t[b * nn + x]; used[T, g["key"][x]] = used.get((T, g["key"][x]), 0) + 1
                for e in range(g["pp"][x], g["pp"][x + 1]): edges += 1; bad += t[b * nn + g["pi"][e]] >= T
        ln = {}
        for (T, k), m in used.items(): q = -(-m // c[k]); bad += q > d; ln[T] = max(ln.get(T, 0), q)
        bar += E; pas += sum(ln.values())
    print(i, "D", d, "violations", bad, "reads", edges, "barriers", bar / B, "passes", pas / B)
