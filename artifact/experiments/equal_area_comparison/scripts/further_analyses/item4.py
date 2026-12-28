""
import json, sys, numpy as np
from pathlib import Path
R = Path("records/revision/priced_results/out_rc3"); T = json.loads((R / "table6.json").read_text())["table6"]; C = json.loads((R / "cv3.json").read_text())
def terms(d):
    t, p, u = d["time_us"], d["parts_us"], d["parts_uJ"]; w, h = (p.get("write_exposed") or [0, 0, 0])[1], (p.get("host") or [0, 0, 0])[1] + (p.get("host_link") or [0, 0, 0])[1]
    store = d["kept_B"] * 0.2222222222e-3 if d["writing_passes"] else 0.0
    return dict(comp=t - w - h - store, write=w + store, host=h, dyn=u["dynamic"][1], wr=(u.get("write") or [0, 0, 0])[1], st=u["static"][1] / t, hostE=(u.get("host") or [0, 0, 0])[1])
def price(x, f): t = x["comp"] * f["comp_t"] + x["write"] * f["write_t"] + x["host"] * f["host_t"]; return t, x["dyn"] * f["comp_e"] + x["wr"] * f["write_e"] + x["st"] * f["stat_e"] * t + x["hostE"] * f["host_e"]
KEYS = ("comp_t", "write_t", "host_t", "comp_e", "write_e", "stat_e", "host_e")

RANGES = {"four chip rows (16 nm and 65 nm)": dict(t=(1.286, 2.097), e=(0.429, 2.581)), "chip rows and Loihi": dict(t=(0.284, 2.097), e=(0.429, 2.581)),
          "all measured rows of Fig. 8(c), FPGA passes included": dict(t=(0.284, 3.98), e=(0.429, 2.581)), "a factor of 1.9 either way (the recorded range)": dict(t=(1 / 1.9, 1.9), e=(1 / 1.9, 1.9)),
          "a factor of 2.6 either way (the worst energy row, both ways)": dict(t=(1 / 2.6, 2.6), e=(1 / 2.6, 2.6)), "a factor of 4 either way": dict(t=(.25, 4), e=(.25, 4))}
n = 100_000; q = lambda v: [float(np.percentile(v, p)) for p in (5, 50, 95)]; out = dict(recorded={k: C["pairs"][f"64|x1_partition over fill|{k}"] for k in ("common", "separate")}, recorded_pairs_batch_16={k: C["pairs"][f"16|x1_partition over fill|{k}"] for k in ("common", "separate")}, within_one_chip=C["within_one_chip"], draws=n, seed=20261228, new={})
print("shares of the two designs at batch 64", {a: {k: round(v, 3) for k, v in terms(T["64"][a]).items()} for a in ("fill", "x1_partition")})
for K in ("64", "16"):
    A, B = terms(T[K]["fill"]), terms(T[K]["x1_partition"]); X = terms(T[K]["x07"])
    for name, r in RANGES.items():
        for mode in ("separate per design", "common to the chip"):
            g = np.random.default_rng(20261228); lu = lambda lo, hi: np.exp(g.uniform(np.log(1 / hi), np.log(1 / lo), n)); draw = lambda: {k: lu(*r["t" if k.endswith("_t") else "e"]) for k in KEYS}
            f0, f1 = draw(), draw(); f1 = f0 if mode.startswith("common") else f1; (t0, e0), (t1, e1), (t2, e2) = price(A, f0), price(B, f1), price(X, f1); rt, re = t1 / t0, e1 / e0
            out["new"][f"batch {K} | {name} | {mode}"] = dict(time_ratio_5_50_95=q(rt), energy_ratio_5_50_95=q(re), share_faster=float((rt < 1).mean()), share_less_energy=float((re < 1).mean()), x07_time_ratio_5_50_95=q(t2 / t0), x07_energy_ratio_5_50_95=q(e2 / e0), x07_share_faster=float((t2 < t0).mean()), x07_share_less_energy=float((e2 < e0).mean()))
            v = out["new"][f"batch {K} | {name} | {mode}"]; print(f"K={K} {name[:52]:52s} {mode[:8]} time {[round(x, 2) for x in v['time_ratio_5_50_95']]} faster {100 * v['share_faster']:.1f}%  energy {[round(x, 2) for x in v['energy_ratio_5_50_95']]} less {100 * v['share_less_energy']:.1f}%  | x07 time {[round(x, 2) for x in v['x07_time_ratio_5_50_95']]} {100 * v['x07_share_faster']:.1f}% energy {[round(x, 2) for x in v['x07_energy_ratio_5_50_95']]}")
json.dump(out, open(sys.argv[1], "w"), indent=1)
