""
import json, sys
sys.path.insert(0, "records/refinement/barrier_elimination/scripts"); import model as M
OLD = json.load(open("records/refinement/barrier_time/breakdown.json")); P, _, _ = M.load(); T = json.load(open(M.SH + "/table.json"))["designs"]; D = {(p.id, p.K): p for p in P}; X = {}
for (n, K) in (("fill", 64), ("x07", 64), ("x1", 64), ("x07", 16), ("x1", 16)):
    p = D[T[n]["batches"][str(K)]["plan"], K]; q = p.q; g = lambda k: q.get(k, 0) or 0; multi = p.store == "one"; load = p.K
    beside = (112 - 39 + 30.1) * (2 / 9) * 1e-3 if multi else 0
    kept = g("carry_in_bytes") + g("carry_out_bytes"); r = {"multiply-accumulates (158.7 fJ)": g("macs") * .1587e-6, "output stage (4.9 pJ per value)": g("lane_ops") * 4.9e-6, "buffer (2.77 pJ per byte)": g("carry_onchip_bytes") * 2.77e-6, "barriers (1 nJ)": p.barriers * 1e-3, "kept values over the DRAM (347.9 pJ per byte)": kept * (325 + beside * 1e3) * 1e-6 if multi else 0,
         "loaded weights over the DRAM (347.9 pJ per byte)": p.WB * (325 + beside * 1e3) * 1e-6 if multi else 0, "cell writes (76 fJ per weight)": g("runtime_written_cells") * 76e-9, "core programming (512 pJ per written core)": g("reprogrammed_cores") / load * 512e-6 if multi else 0, "static power x time": p.watts * p.t0, "host and its link": p.host}
    X[f"{n}|{K}"] = dict(sum=sum(r.values()), toolchain=p.e0, static_mW=p.watts * 1e3, terms=r); print(n, K, "sum", round(sum(r.values()), 2), "toolchain", round(p.e0, 2), "static mW", round(p.watts * 1e3, 2), {k: round(v, 3) for k, v in r.items()}, "macs", g("macs"), "kept", kept, "WB", p.WB)
json.dump(X, open(M.SH + "/energy_sum.json", "w"), indent=1)
