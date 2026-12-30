""
import json, sys; sys.path.insert(0, "records/refinement/barrier_time/scripts"); from model import *
P, bad, chk = load(); S = json.load(open(BR + "/out/share_all.json")); LIM = 40960; Q = {q: json.load(open(f"{BR}/out/price/{q}.json")) for q in S}
D = {(p.id, p.K): p for p in P}; mx = max(abs(S[p.id]["passes"] - p.passes) for p in P if p.id in S)
def t(p, v, b, w): return v["passes"] * TC * 1e-3 + p.lane + p.kept + p.link + v["barriers"] * b * 1e-3 + p.WB * max(w, TS) * 1e-3
CLS = {"R10-s128_224_256_256": 128, "R18-w050": 128, "R18-w100": 256, "R18-w071": 256}
def fits(i, v, strict): return v["waiting_with_read_interval_B" if strict else "waiting_B"] + ((S[i]["B"] - 1) * CLS[S[i]["arch"]] if Q[i]["store"] == "none" else 0) <= LIM
def best(arch, K, b, w, strict=True, ids=None):
    c = [(t(p, v, b, w), p.id, int(d), v["passes"], v["barriers"]) for p in P if p.K == K and p.arch == arch and p.N == 242 and p.id in S and (ids is None or p.id in ids) for d, v in S[p.id]["step"].items() if d == "1" or fits(p.id, v, strict)]
    return min(c)
if __name__ == "__main__":
    print("largest difference of passes, fast twin and toolchain:", mx); FIX = {"fill": {64: "s_R10-s128_224_256_256_N242_B16", 16: "s_R10-s128_224_256_256_N242_B16", 1: "s_R10-s128_224_256_256_N242_B1"}, "x1": dict.fromkeys((64, 16, 1), "k137"), "x07": dict.fromkeys((64, 16, 1), "k113"), "half": {64: "s_R18-w050_N242_B16", 16: "s_R18-w050_N242_B16", 1: "s_R18-w050_N242_B1"}}
    A = dict(fill="R10-s128_224_256_256", x1="R18-w100", x07="R18-w071", half="R18-w050"); out = dict(what="time (us) if up to D products per core share one barrier; own what-if, not a price of the toolchain", rows=[])
    for strict in (True, False):
        for K in (64, 16, 1):
            for b in (20, 50, 100, 465, 2000):
                for mode in ("fixed", "best"):
                    r = {a: best(A[a], K, b, W0, strict, {FIX[a][K]} if mode == "fixed" else None) for a in A}
                    out["rows"].append(dict(strict_buffer=strict, batch=K, barrier_ns=b, plans=mode, **{a: dict(time_us=v[0], plan=v[1], D=v[2], passes=v[3], barriers=v[4]) for a, v in r.items()}, ratio_x1=r["x1"][0] / r["fill"][0], ratio_x07=r["x07"][0] / r["fill"][0]))
                    if b in (20, 100, 465, 2000): print("strict" if strict else "toolchain's reading", "K", K, "b", b, mode, {a: (round(v[0], 1), v[1][:6], "D", v[2], round(v[3]), round(v[4], 1)) for a, v in r.items()}, "x1", round(r["x1"][0] / r["fill"][0], 3), "x07", round(r["x07"][0] / r["fill"][0], 3))
    json.dump(out, open(sys.argv[1], "w"), indent=0)
