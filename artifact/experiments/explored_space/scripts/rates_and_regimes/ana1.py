""
import sys, os, json, math, time
os.environ.setdefault("EXP1_TMP", os.path.join(os.environ["K"], "tmp/profiles")); sys.path.insert(0, "records/revision/exploration")
from lib import *
from mimarsinan.deployment_record.cost.absolute.walls.rate import least_batch
net, chip, cores, order, bits, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), Path(sys.argv[6]); t0 = time.time()
case = Case(net, chip); core = dict(case.spec["cores"][0])
if bits == 8:
    case.core_fields.update(cells_per_weight=2 * int(core.get("cells_per_weight", 2)), max_neurons=int(core["max_neurons"]) // 2); case.declared["weight_bits"] = 8
if cores == 0: cores = int(core.get("count", 1))
r = dict(network=net, chip=chip, cores=cores, order=order, weight_bits=bits, core=core, rate_hz=RATE_HZ, lifetime_hours=LIFETIME_HOURS)
try:
    census = case.census(cores); sch = case.plan(census, cores, order); pl = case.platform(cores, order); c = pl["cores"][0]
    r.update(resolved_core={k: c.get(k) for k in ("max_axons", "max_neurons", "count", "cells_per_weight", "write_granularity")}, weight_bits_resolved=pl.get("weight_bits"), weight_cells=census.logical_cells, x_w=census.logical_cells / (cores * c["max_axons"] * c["max_neurons"]), plan=loaded(sch), readings=[])
    for host in (True, False):
        for k in KS:
            p = case.platform(cores, order, stores_of(chip)[0], k, host); pr = LD.price_scheduled(case.network, census, sch, p); row = LD.ladder_row(case.network, census, pr, p, SL.READING)
            T = {n: v for n, v in pr.write_law["terms"].items() if v is not None}; e2e, wx = T.get("e2e_latency_s"), T.get("latency_write_exposed_s"); q = dict(host=host, K=k, time_s=e2e, write_s_per_inference=wx, lifetime_h=T.get("lifetime_hours"), host_s=T.get("latency_host_s"), link_s=T.get("latency_host_link_s"), energy_mj=T.get("energy_per_inference_mj"), refusals={n: str(v)[:200] for n, v in pr.write_law["refusals"].items()}, min_batch=row.get("min_batch"))
            if e2e and wx is not None:
                q["least_batch_rate"] = []; q["write_time_alone"] = []; q["time_without_writes_s"] = []
                for e in range(3):
                    w = wx[e] * k; b = least_batch(RATE_HZ, w, e2e[e] - wx[e]); q["least_batch_rate"].append(b if math.isfinite(b) else "none"); q["write_time_alone"].append(RATE_HZ * w); q["time_without_writes_s"].append(e2e[e] - wx[e])
            r["readings"].append(q)
    r["written_passes"], r["most_writes_of_a_cell"], r["written_bytes"] = pr.written_passes, pr.max_writes[0], pr.period_bytes
except Refused as e: r["refusal"] = e.mark
r["wall_s"] = round(time.time() - t0, 1); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(r, indent=1, default=str))
h = next((q for q in r.get("readings", []) if q["host"] and q["K"] == 64), {}); print(net, chip, cores, order, bits, "x_w", r.get("x_w"), "K_E", (h.get("min_batch") or {}).get("k_endurance_census"), (h.get("min_batch") or {}).get("k_endurance_closed_fluid"), "K_r", h.get("least_batch_rate"), "writes alone", h.get("write_time_alone"), "without writes", h.get("time_without_writes_s"), r.get("refusal"), r["wall_s"])
