""
import json
from pathlib import Path
from nets import *


def collect(key, params, state, *, record, images=None, golden=512):
    import numpy as np, common, harvest, inventory
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes
    from mimarsinan.mapping.support.wavefront_stages import input_slot, program_slots
    from plan_rows import period_rows, writes
    tag, seed, B = params["tag"], params["seed"], params["inputs_per_run"]; row = common.ROWS / key; ses = harvest._session(key); work = Path(ses["working_directory"]); e = params["manifest"]["expected"]
    _x, y = harvest.e01_inputs(inventory.member(key.split(".")[0])); n = images or len(y); y = y[:n]; parts = row / "parts"; dep, ref = harvest._join(parts, "packed_fp64", n), harvest._join(parts, "ref_fp64", n)
    if dep is None or ref is None: raise SystemExit(f"REFUSED: {key}: the parts do not cover images 0 to {n}")
    p = dep.argmax(1); out = {"row": key, "record": bool(record), "network": params["network"], "tag": tag, "seed": seed, "cores": params["cores"], "inputs_per_run": B, "images": n, "split": "development"}
    out["outputs"] = {"compared": int(dep.size), "differ": int((dep != ref).sum()), "max_abs_delta": float(np.abs(dep - ref).max()), "classes_differ": int((p != ref.argmax(1)).sum()), "reference": "the network mapped without core limits (identity program of this run's IR at unbounded geometry), float64, same executor", "digest": common.sha256_array(dep), "reference_digest": common.sha256_array(ref)}
    b3f = B3 / "out/run/rows" / b3_row(tag, seed); b3o = np.load(b3f / "packed_fp64.npy")[:n]; b3j = json.loads((b3f / "b3.json").read_text())
    out["outputs_against_b3"] = {"row": b3f.name, "compared": int(dep.size), "differ": int((dep != b3o).sum()), "b3_digest": b3j["outputs"]["digest"], "same_checkpoint": b3j["checkpoint_sha256"] == params["checkpoint_sha256"]}

    m = harvest.load_mapping(ses); platform = json.loads((work / "Model Configuration.platform_constraints_resolved.json").read_text()); passes = mapping_program_passes(m); b = period_rows(passes); neural = [q for q in m.stages if q.kind == "neural"]; shards = [json.loads(q.read_text()) for q in sorted(parts.glob("shard_*.json"))]
    per = {}
    for q in neural:
        if input_slot(q) is not None: per.setdefault((q.schedule_segment_index, q.schedule_pass_index), set()).add(input_slot(q).slot)
    stages = [sum(1 for q in neural if input_slot(q) is not None and input_slot(q).slot == s) for s in range(B)] if B > 1 else [len(neural)]
    out["pipeline"] = {"input_slots": program_slots(m.stages), "stages": len(m.stages), "stages_per_slot": sorted(set(stages)), "passes": b["passes"], "passes_that_serve_several_inputs": sum(len(v) > 1 for v in per.values()), "most_inputs_in_one_pass": max((len(v) for v in per.values()), default=1), "executed_images_per_slot": shards[0]["images_per_slot"] if B > 1 else None, "run_in_pass_order": shards[0].get("run_in_pass_order")}
    executed = (out["pipeline"]["input_slots"] == B and len(shards[0]["images_per_slot"]) == B and min(shards[0]["images_per_slot"]) > 0 and out["pipeline"]["passes_that_serve_several_inputs"] > 0) if B > 1 else out["pipeline"]["input_slots"] is None
    order = shards[0].get("run_in_pass_order") or {}

    plan = json.loads((common.ROWS.parent / "plan" / f"{tag}.json").read_text()); w = writes(passes, platform); rec = json.loads((work / "deployment_record.json").read_text()); s = rec["schedule"]; waves = s["wavefronts"]; loaded, at = [], 0; bits = int(platform.get("activation_bits") or 4)
    for g in waves: loaded.append(max(b["tiles"][g["first_pass"]: g["first_pass"] + g["passes"]])); at = max(at, g["first_pass"] + g["passes"])
    if at < len(b["tiles"]): loaded.append(max(b["tiles"][at:]))
    need = max(-(-g["onchip_peak_live_elements"] * bits // 8) for g in waves); crossing = [e["values_out_B"], e["values_in_B"]]; live = -(-s["carry"]["peak_live_bytes"] * bits // 8)
    c = {"passes per run": [b["passes"], e["passes_per_run"], plan["rows"]["passes"]], "writing passes per batch": [w["writing_passes_per_batch"], e["writing_passes_per_batch"], plan["writes"]["writing_passes_per_batch"]], "bytes written per batch": [w["written_bytes_per_batch"], plan["writes"]["written_bytes_per_batch"]],
         "cores declared": [ses["declared_count"], e["declared_cores"]], "barriers per run": [s["sync_count"], e["barriers_per_run"], plan["schedule_census"][1]], "barrier interval of each pass": [b["intervals"], plan["rows"]["intervals"]], "buffer, values kept inside a group (B)": [need, e["buffer_need_B"], plan["buffer_need_B"]], "buffer, all values kept (B)": [live, e["live_values_B"], plan["live_values_B"]],
         "cores of each pass": [b["tiles"], plan["rows"]["tiles"]], "cells of each pass": [b["cells"], plan["rows"]["cells"]], "cores written in each pass": [b["written"], plan["rows"]["written"]]}
    out["program"] = {k: {"built": v[0], "plan": v[1], "equal": all(x == v[0] for x in v[1:])} if len(json.dumps(v[0])) < 80 else {"built_sha256": common.sha256_bytes(json.dumps(v[0]).encode()), "plan_sha256": common.sha256_bytes(json.dumps(v[1]).encode()), "equal": v[0] == v[1]} for k, v in c.items()}
    out["buffer_declared_B"] = int(platform["carry_buffer_bytes"]); out["fits_the_buffer"] = (max(need, live) if not w["writing_passes_per_batch"] else need) <= out["buffer_declared_B"]; out["price"] = plan["price"]; out["program_equals_the_plan"] = all(v["equal"] for v in out["program"].values())
    st = {q["name"]: json.loads(q["detail"]) | {"passed": q["passed"]} for q in rec["accuracy"]["certificates"] if q["backend"] == "static"}
    out["static_check"] = {k.replace("static_program_check_", ""): {"verdict": v.get("verdict"), "verified_for_every_input": bool(v["passed"]) and str(v.get("verdict", "")).startswith("verified for every input against the IR at unbounded geometry"), "failures": v.get("failures")} for k, v in st.items()}
    hc = harvest.host_condition(rec); out["host_condition"] = {k: hc.get(k) for k in ("status", "program_host_ops")}; out["deployment_correct"] = int((p == y).sum()); out["b3_deployment_correct"] = b3j["deployment_correct"]; out["training_record_correct"] = params["training_count"]
    res = json.loads((row / "result.json").read_text()); out["driver"] = {"K9_correct": res["K9"]["correct"], "K6_int64_reference": res.get("K6") and {k: res["K6"].get(k) for k in ("samples", "mismatched_outputs", "passed", "refused")}, "K11_document": res["K11"]["passed"], "K14_census_difference": (res.get("K14") or {}).get("difference"), "no_weight_update": (res.get("no_update") or {}).get("passed"),
                                   "K4": res["K4_K5_pipeline"].get("K4_value_parity_gate"), "K5": res["K4_K5_pipeline"].get("K5_value_twin_certificate"), "K3": (res.get("K3") or {}).get("passed")}
    out.update(checkpoint=params["checkpoint"], checkpoint_sha256=params["checkpoint_sha256"], document=params["document"], document_sha256=params["document_sha256"], tree=state, session_s=round(ses["wall_s"]), step_walls_s=ses["step_walls_s"], session_peak_gb=round(ses["peak_rss_kb"] / 1e6, 1), program_file=str(work / "hybrid_mapping.pickle"), program_sha256=common.sha256_file(work / "hybrid_mapping.pickle"), config_sha256=ses["config_sha256"], row_folder=str(row))
    d_ = out["driver"]; k6 = d_.get("K6_int64_reference") or {}
    out["conditions"] = {"static verification: Theorem 1 for every input": out["static_check"]["theorem1"]["verified_for_every_input"], "static verification: Proposition 2 for every input": out["static_check"]["proposition2"]["verified_for_every_input"], "all 5,000 images": n == 5000, "0 outputs differ from the network without core limits": out["outputs"]["differ"] == 0,
                         "0 outputs differ from package B3": out["outputs_against_b3"]["differ"] == 0 and out["outputs_against_b3"]["same_checkpoint"], "0 outputs differ from the int64 reference on 512 images": bool(k6.get("passed")) and k6.get("samples") == golden, "program equals the priced plan": out["program_equals_the_plan"], "fits the 40 KB buffer": out["fits_the_buffer"], "every input slot ran": bool(executed)} | {"a batch of 64 in the stated order, passes reversed inside each interval: 0 outputs differ, and the buffer, the values that cross the chip and the loads are the plan's": order.get("differ_from_the_run_input_by_input") == 0 and order.get("passes") == b["passes"] and -(-order.get("most_values_in_the_buffer", 0) * bits // 8) == need and order.get("intervals") == len(set(b["intervals"])) and order.get("values_left_in_the_buffer") == 0 and order.get("loads") == len({q.schedule_pass_index for q in neural if not getattr(q, "schedule_weights_resident", False)}) and [-(-order.get(k, -1) * bits // 8) for k in ("values_out_per_run", "values_in_per_run")] == crossing}
    common.atomic_write_json(row / "shared.json", out); print(json.dumps({k: out.get(k) for k in ("row", "record", "images", "outputs", "outputs_against_b3", "pipeline", "conditions", "deployment_correct")}, indent=1)); print({k: (v.get("built"), v["equal"]) for k, v in out["program"].items()}); print(out["static_check"]); return 0
