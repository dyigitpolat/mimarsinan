""
import json, pickle, sys
from pathlib import Path
R = Path("records/revision/priced_results/out_rc3"); J = lambda p: json.loads(Path(p).read_text())
T = J(R / "table6.json"); jobs = {j["id"]: j for j in J(R / "jobs_fronts.json")}
DOC = {"half": 467, "filling ResNet-10": 442, "x1/sqrt2": 113, "x1": 137, "x1, group limit (not in Table VI)": 142}
big = T["larger_chip"]["64"][0]; DOC["x1 on 740 cores"] = big["job"]
W4 = {}
def struct(a):
    f = R / f"struct/{a}.pkl"; f = f if f.exists() else Path(f"records/revision/filling_networks/price/out/struct_{a}.pkl")
    return pickle.load(open(f, "rb"))
out = {}
for n, i in DOC.items():
    j, q = jobs[i], J(R / f"fronts/{i}.json"); d = struct(j["arch"]); specs, prod = d["specs"], d["prod"]; lv = [int(s.latency_tag or 0) for s in specs]; levels = sorted(set(lv))
    part = j["part"]; ends, at = [], 0
    for m in part: at += m; ends.append(levels[at - 1])
    last = {}
    for k, pr in enumerate(prod):
        for p in pr: last[p] = max(last.get(p, -1), lv[k])
    keep = [sum(int(specs[p].output_count) for p, l in last.items() if lv[p] <= e < l) / 2 for e in ends[:-1]]
    group = lambda l: next(g for g, e in enumerate(ends) if l <= e); cross = sum(int(specs[p].output_count) for p, l in last.items() if group(lv[p]) < group(l)) / 2
    store = "one" if j["side"] == "rewrite" else "none"; r = {}
    for K in (64, 16, 1):
        a, g = q["k"].get(f"study|{store}|{K}"), q["k"].get(f"g22|host|{K}")
        und = q["k"].get(f"study|undeclared|{K}")
        r[K] = dict(study=dict(time_us=a["t_us"], energy_uJ=a["e_uJ"], energy_uJ_as_printed=(und if store == "none" else a)["e_uJ"][1], written_B_per_inference=a["write_B"]), g22=g and dict(time_us=g["t_us"], energy_uJ=g["e_uJ"], area_mm2=g["area_mm2"], fixed_mm2=g["fixed_mm2"], parts_us=g["parts_us"], parts_uJ=g["parts_uJ"], written_B_per_inference=g["write_B"]))
        if store == "one": r[K]["study"]["eight_devices_energy_uJ"] = q["k"][f"study|eight|{K}"]["e_uJ"][1]; r[K]["study"]["eight_devices_time_us"] = q["k"][f"study|eight|{K}"]["t_us"][1]
    out[n] = dict(job=i, arch=j["arch"], cores=j["N"], passes=q["k"][f"study|{store}|64"]["passes"], writing_passes=q["k"][f"study|{store}|64"]["written"], tiles_per_group=j["tiles"], levels_per_group=part,
                  onchip_buffer_declared_B=j["keys"]["carry_buffer_bytes"], onchip_buffer_used_B=q["peak_B"], kept_at_each_boundary_B_per_input=keep, crossing_B_per_input=cross, crossing_priced_B=q["k"][f"study|{store}|64"]["carry_in"],
                  weights=d["params"], weight_store_B=d["params"] / 2, kept_values_store_B={K: K * max(keep) for K in (64, 16, 1)}, k=r)
json.dump(out, open(sys.argv[1], "w"), indent=1)
for n, v in out.items():
    print(f"{n:34s} job {v['job']} cores {v['cores']} passes {v['passes']},{v['writing_passes']} buffer {v['onchip_buffer_used_B']} of {v['onchip_buffer_declared_B']}; kept/input {v['kept_at_each_boundary_B_per_input']} cross {v['crossing_B_per_input']} = {v['crossing_priced_B']}; weights {v['weights']} store {v['weight_store_B']/1e6:.2f} MB + kept {{64: {v['kept_values_store_B'][64]/1e6:.3f}, 16: {v['kept_values_store_B'][16]/1e6:.3f}}} MB")
    for K, r in v["k"].items():
        s, g = r["study"], r["g22"]; print(f"    K={K}: study {s['time_us'][1]:.1f} us {s['energy_uJ'][1]:.2f} uJ (printed basis {s['energy_uJ_as_printed']:.2f}) wr {s['written_B_per_inference']}", f"| g22 {g['time_us'][1]:.1f} us [{g['time_us'][0]:.0f}, {g['time_us'][2]:.0f}] {g['energy_uJ'][1]:.2f} uJ [{g['energy_uJ'][0]:.1f}, {g['energy_uJ'][2]:.1f}] area {g['area_mm2']} fixed {g['fixed_mm2']}" if g else "no g22")
