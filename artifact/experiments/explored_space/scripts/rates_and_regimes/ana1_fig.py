""
import json, sys; from pathlib import Path
O = Path(sys.argv[1]); out = dict(record=False, rate_per_s=30, service_life_h=43800, series=[])
for f, label in (("tv_resnet50_neurram_48_shared_8", "ResNet-50 on NeuRRAM"), ("tv_resnet18_hermes_64_64_shared_4", "ResNet-18 on HERMES-64")):
    p = O / f"ana1/{f}.json"
    if not p.exists(): continue
    r = json.loads(p.read_text()); h = next(q for q in r["readings"] if q["host"] and q["K"] == 64); x = r["x_w"]; m = h["min_batch"]; e = [v / (x - 1) for v in m["k_endurance_closed_fluid"]]; tw = [v * 64 for v in h["write_s_per_inference"]]; tc = h["time_without_writes_s"]
    xs = [1 + 0.02 * 1.03 ** i for i in range(260)]; xs = [v for v in xs if v <= 40]; kr = lambda v, i: (30 * tw[i] * v / x) / (1 - 30 * tc[i]) if 30 * tc[i] < 1 else None
    out["series"].append(dict(label=label, x_w=x, cores=r["cores"], endurance_per_overflow=dict(low=e[0], nominal=e[1], high=e[2]), endurance_at_x=m["k_endurance_closed_fluid"], endurance_census=m["k_endurance_census"], rate_at_x=[kr(x, i) for i in range(3)], write_time_alone_at_x=[30 * t for t in tw], time_without_writes_s=tc, x=xs, endurance_low_end=[e[0] * (v - 1) for v in xs], endurance_nominal=[e[1] * (v - 1) for v in xs], endurance_high_end=[e[2] * (v - 1) for v in xs], rate=[kr(v, 1) for v in xs], write_time_alone=[30 * tw[1] * v / x for v in xs], source=str(p)))
(O / "fig_chipprops_b.json").write_text(json.dumps(out, indent=1)); print([(s["label"], round(s["x_w"], 2), s["endurance_at_x"], s["rate_at_x"], s["write_time_alone_at_x"]) for s in out["series"]])
