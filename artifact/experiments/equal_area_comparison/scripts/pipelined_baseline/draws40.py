""
import json, sys, numpy as np
from pathlib import Path
PB = Path("records/revision/equal_area"); T = json.loads((PB / "out/table6.json").read_text())["table6"]
def terms(d):
    t, p, u = d["time_us"], d["parts_us"], d["parts_uJ"]; w, h = (p.get("write_exposed") or [0, 0, 0])[1], (p.get("host") or [0, 0, 0])[1] + (p.get("host_link") or [0, 0, 0])[1]
    store = d["crossing_the_chip_boundary_B"] * 0.2222222222e-3 if d["writing_passes"] else 0.0
    return dict(comp=t - w - h - store, write=w + store, host=h, dyn=u["dynamic"][1], wr=(u.get("write") or [0, 0, 0])[1], st=u["static"][1] / t, hostE=(u.get("host") or [0, 0, 0])[1])
def price(x, f): t = x["comp"] * f["comp_t"] + x["write"] * f["write_t"] + x["host"] * f["host_t"]; return t, x["dyn"] * f["comp_e"] + x["wr"] * f["write_e"] + x["st"] * f["stat_e"] * t + x["hostE"] * f["host_e"]
KEYS = ("comp_t", "write_t", "host_t", "comp_e", "write_e", "stat_e", "host_e")
RANGES = {"all measured rows of Fig. 8(c), FPGA passes included": dict(t=(0.284, 3.98), e=(0.429, 2.581)), "chip rows and Loihi": dict(t=(0.284, 2.097), e=(0.429, 2.581)), "four chip rows (16 nm and 65 nm)": dict(t=(1.286, 2.097), e=(0.429, 2.581)), "a factor of 1.9 either way": dict(t=(1 / 1.9, 1.9), e=(1 / 1.9, 1.9))}
n = 100_000; q = lambda v: [float(np.percentile(v, p)) for p in (5, 50, 95)]; out = dict(draws=n, seed=20261228, designs={K: {a: {k: T[K][a][k] for k in ("time_us", "energy_uJ", "inputs_in_flight")} for a in ("fill", "x07", "x1")} for K in ("64", "16", "1")}, pairs={})
for K in ("64", "16", "1"):
    A = terms(T[K]["fill"])
    for name, r in RANGES.items():
        for mode in ("shared by both designs", "separate for each design"):
            for a in ("x1", "x07"):
                g = np.random.default_rng(20261228); lu = lambda lo, hi: np.exp(g.uniform(np.log(1 / hi), np.log(1 / lo), n)); draw = lambda: {k: lu(*r["t" if k.endswith("_t") else "e"]) for k in KEYS}
                f0, f1 = draw(), draw(); f1 = f0 if mode.startswith("shared") else f1; (t0, e0), (t1, e1) = price(A, f0), price(terms(T[K][a]), f1); v = out["pairs"][f"batch {K} | {a} over fill | {name} | {mode}"] = dict(time_ratio_5_50_95=q(t1 / t0), energy_ratio_5_50_95=q(e1 / e0), share_faster=float((t1 < t0).mean()), share_less_energy=float((e1 < e0).mean()))
                if name.startswith("all"): print(f"K={K} {a} {mode:26s} time {[round(x, 2) for x in v['time_ratio_5_50_95']]} faster {100 * v['share_faster']:.1f}%  energy {[round(x, 2) for x in v['energy_ratio_5_50_95']]} less {100 * v['share_less_energy']:.1f}%")
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
