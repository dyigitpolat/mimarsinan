""
import json
from nets import *
C = DP / "configs"; C.mkdir(exist_ok=True); rows = []
for tag, plan in PLANS.items():
    name, _p, b, cores, _t, arch, folder, pre, old, shape = NETS[tag]; j = next(j for j in json.loads(Path(plan["jobs"]).read_text()) if j["id"] == plan["id"]); q = json.loads((Path(plan["prices"]) / f"{plan['id']}.json").read_text()); v = next(x for k, x in q["k"].items() if k.endswith("|64")); over = "write_bytes_beside_pass" in j["keys"]; assert j["arch"] == arch and not v["refused"]; B = j["B"]; cores = j["N"]; assert "passes" in v
    for s in SEEDS:
        key = row_key(tag, s); src = folder / f"{pre}s{s}.T-INT.b.{old}.256x64.json"; d = json.loads(src.read_text()); pc = d["platform_constraints"]; d["experiment_name"] = key.replace(".", "__"); d["deployment_parameters"]["model_config"] = dict(shape)
        for k in ("batch_pipeline_slots", "carry_input_slots", "wavefront_group_ends", "wavefront_group_cores", "products_per_barrier", "unshared_layers_share_passes", "group_serves_batch", "write_bytes_beside_pass", "transfer_bytes_beside_pass"): pc.pop(k, None)
        own = pc["layer_copies"]["copies"]; new = j["keys"]; pc.update({k: x for k, x in new.items() if k != "layer_copies"}); pc["layer_copies"] = {"allocation": new["layer_copies"]["allocation"], "copies": {l: n for l, n in new["layer_copies"]["copies"].items() if l in own}}
        assert set(own) == set(pc["layer_copies"]["copies"]), (tag, set(own) ^ set(new["layer_copies"]["copies"])); pc["max_schedule_passes"] = max(int(new.get("max_schedule_passes", 0)), 32768 if B > 1 else 8192); pc["carry_buffer_bytes"] = BUFFER; pc.update({"inference_batch_K": 64} if over else {})
        if B > 1: pc["carry_input_slots"] = 16
        d["deployment_parameters"]["simulation_batch_size"] = 2000; pc["target_overrides"]["cores"] = {"note": f"256x64 cores, the chip of Table V with a buffer of 40 KB, {cores} cores, on-chip bias", "value": [{"count": cores, "has_bias": True, "max_axons": 256, "max_neurons": 64}]}
        d["platform_constraints"] = dict(sorted(pc.items())); f = C / f"{key}.json"; f.write_text(json.dumps(d, indent=1) + "\n"); o = json.loads(src.read_text())["platform_constraints"]; Q = v["quantities"]
        rows.append(dict(row=key, tag=tag, network=name, seed=s, plan=plan["id"], config_sha256=sha(f), derived_from=str(src), derived_from_sha256=sha(src), changed=sorted(k for k in set(pc) | set(o) if pc.get(k) != o.get(k)),
            expected=dict(passes_per_run=round(Q["pass_count"] * B), barriers_per_run=round(Q["sync_count"] * B), writing_passes_per_batch=v["written"], declared_cores=cores, buffer_need_B=q["peak_B"], live_values_B=round(Q["carry_peak_live_value_bytes"]), inputs_per_run=B, products_per_barrier=new.get("products_per_barrier", 1), overlap=over, time_us=v["t_us"][1], energy_uJ=v["e_uJ"][1], values_out_B=round(v["carry_out"]), values_in_B=round(v["carry_in"]))))
(C / "MANIFEST.json").write_text(json.dumps(dict(format="paper-plans/1", rows=rows), indent=1) + "\n")
for r in rows[::5]: print(r["row"], r["changed"], r["expected"])
