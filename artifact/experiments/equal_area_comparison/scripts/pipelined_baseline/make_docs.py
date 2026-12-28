""
import copy, json
from nets import *
C = PB / "configs"; C.mkdir(exist_ok=True); rows = []
BASE = {"fill": (R / "filling_networks/price/configs", "B6b"), "half": (R / "replication_pricing/configs", "B6b"), "big": (R / "replication_pricing/configs", "B6p"), "big1": (R / "replication_pricing/configs", "B6p")}
PLAN = {"fill": "s_R10-s128_224_256_256_N242_B16", "half": "s_R18-w050_N242_B16", "big": "s_R18-w100_N740_B16", "big1": "s_R18-w100_N740_B1"}
jobs = {j["id"]: j for j in json.loads((PB / "out/jobs_single.json").read_text())}
for tag, (name, pre, b, cores, B, _t, arch, seeds) in NETS.items():
    folder, old = BASE[tag]; j = jobs[PLAN[tag]]; q = json.loads((PB / f"out/price/{PLAN[tag]}.json").read_text()); v = q["k"]["study|none|64"]; assert not v["refused"] and all(q["check"].values())
    for s in seeds:
        key = row_key(tag, s); src = folder / f"{pre}s{s}.T-INT.b.{old}.256x64.json"; d = json.loads(src.read_text()); pc = d["platform_constraints"]
        d["experiment_name"] = key.replace(".", "__"); pc["carry_buffer_bytes"] = BUFFER; pc["max_schedule_passes"] = pc["max_schedule_passes"] if tag in ("fill", "half") else 32768 if B > 1 else 8192
        for k in ("batch_pipeline_slots", "carry_input_slots", "wavefront_group_ends", "wavefront_group_cores"): pc.pop(k, None)
        if B > 1: pc.update(batch_pipeline_slots=B, carry_input_slots=16)
        own = pc["layer_copies"]["copies"]; pc["layer_copies"] = {"allocation": "resident", "copies": {l: n for l, n in j["keys"]["layer_copies"]["copies"].items() if l in own}}; assert tag.startswith("big") or pc["layer_copies"]["copies"] == own; d["deployment_parameters"]["simulation_batch_size"] = 2000; pc["target_overrides"]["cores"] = {"note": f"256x64 cores, the chip of Table VI with a buffer of 40 KB, {cores} cores, on-chip bias", "value": [{"count": cores, "has_bias": True, "max_axons": 256, "max_neurons": 64}]}
        d["platform_constraints"] = dict(sorted(pc.items())); f = C / f"{key}.json"; f.write_text(json.dumps(d, indent=1) + "\n"); o = json.loads(src.read_text())
        rows.append(dict(row=key, network=name, seed=s, config=str(f), config_sha256=sha(f), derived_from=str(src), derived_from_sha256=sha(src), changed=sorted(k for k in set(pc) | set(o["platform_constraints"]) if pc.get(k) != o["platform_constraints"].get(k)),
            expected=dict(passes_per_run=v["passes"], writing_passes_per_batch=v["written"], loading_passes=2, declared_cores=cores, tiles_loaded_per_group=j["expect"]["tiles"], buffer_need_B=q["peak_B"], live_values_B=-(-q["carry"]["peak_live_bytes"] * 4 // 8), inputs_per_run=B, price_file=f"out/price/{PLAN[tag]}.json")))
(C / "MANIFEST.json").write_text(json.dumps(dict(format="pipebase-plans/1", chip="COMPASS-geometry study, 242 (or 740) cores of 256 x 64, 40,960 B inter-pass buffer", rows=rows), indent=1) + "\n")
for r in rows: print(r["row"], r["changed"], r["expected"])
