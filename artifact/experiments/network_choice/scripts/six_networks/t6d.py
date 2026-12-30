""
import numpy as np; from t6lib import *; import plan as PLN
A = json.load(open(T6 / "a.json")); SIM = json.load(open(T6 / "sim.json")); P = read(T6 / "price_a"); E = json.load(open(T6 / "e.json")); S, W, T = 8 / 91, 1 / 2912, 2 / 9 * 1e-3; n = 100_000
KEYS, RG = ("comp_t", "write_t", "host_t", "comp_e", "write_e", "stat_e", "host_e"), dict(t=(.284, 3.98), e=(.429, 2.581)); q3 = lambda v: [round(float(np.percentile(v, p)), 3) for p in (5, 50, 95)]
def cost(a, side, f, K="64"):
    c = A[a]["batches"][K]["chosen"]; r = next(x for x in P[a, "once" if side == "single" else "rewrite"] if x["plan"] == c["plan"] and x["K"] == int(K)); t = E[f"{a}|{K}"]["time_split_us"]; m = r["cell"]["terms"]; g = lambda k: m[k]["nominal"] * 1e3
    if side == "single": tm = (t["barriers"] + t["passes"] + t["output_stage"]) * f["comp_t"]
    else:
        z = SIM[f"{c['plan']}:{K}"]; tm = (t["barriers"] + t["output_stage"]) * f["comp_t"] + (z["write_alone_B"] * W + z["moved_alone_B"] * T) * f["write_t"] / int(K)
        for p, w, x, k in z["intervals"]: tm = tm + k * np.maximum(p * S * f["comp_t"], (w * W + x * T) * f["write_t"]) / int(K)
    tm = tm + t["host_link"] * f["host_t"]; en = g("energy_dynamic_mj") * f["comp_e"] + (g("energy_write_mj") if "energy_write_mj" in m else 0) * f["write_e"] + r["cell"]["watts"] * f["stat_e"] * tm + g("energy_host_mj") * f["host_e"]; return tm, en, r
one = {k: np.ones(1) for k in KEYS}; O = {}
for a, s in SIX: t, e, r = cost(a, s, one); assert abs(t[0] / r["time_us"] - 1) < 1e-5 and abs(e[0] / r["energy_uJ"] - 1) < 2e-3, (a, t, e, r["time_us"], r["energy_uJ"])
PAIRS6 = [("R18-w100", "R10-s128_224_256_256"), ("R10-w100", "R18-s64_128_168_176"), ("R10-w100", "R10-s128_224_256_256")]
for x, y in PAIRS6:
    for mode in ("shared by both designs", "separate for each design"):
        g = np.random.default_rng(20261228); draw = lambda: {k: np.exp(g.uniform(np.log(1 / RG["t" if k.endswith("_t") else "e"][1]), np.log(1 / RG["t" if k.endswith("_t") else "e"][0]), n)) for k in KEYS}; f0, f1 = draw(), draw(); f1 = f0 if mode.startswith("shared") else f1
        t0, e0, _ = cost(y, "single", f0); t1, e1, _ = cost(x, "reload", f1); O[f"{name(x)} against {name(y)} | {mode}"] = dict(share_faster=float((t1 < t0).mean()), share_less_energy=float((e1 < e0).mean()), time_ratio_5_50_95=q3(t1 / t0), energy_ratio_5_50_95=q3(e1 / e0))
json.dump(dict(draws=n, seed=20261228, ranges=RG, batch=64, pairs=O), open(T6 / "d.json", "w"), indent=1)
for k, v in O.items(): print(k, v)
