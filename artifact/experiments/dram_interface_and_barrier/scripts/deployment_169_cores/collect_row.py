""
import json, pickle, re, sys, time
from pathlib import Path
from nets import *
SLOT = json.loads((R / "priced_results/out_prep/slots.json").read_text())["slots"]
IFACE = json.loads((R / "dram_interface/price/n169_1.json").read_text())["k"]
E2E_RECORDS = Path("records/e2e/records")


def slot(name, unit=None): return next(s for s in SLOT if s["slot"] == name and (unit is None or s["unit"] == unit))


def collect(key, params, state, *, record, images=None, golden=512):
    import numpy as np, common, harvest, inventory
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes
    from plan_rows import period_rows, writes
    tag, seed, col = params["tag"], params["seed"], NETS[params["tag"]][6]; row = common.ROWS / key; ses = harvest._session(key); work = Path(ses["working_directory"]); e = params["manifest"]["expected"]
    _x, y = harvest.e01_inputs(inventory.member(key.split(".")[0])); n = images or len(y); y = y[:n]; parts = row / "parts"
    dep, ref = harvest._join(parts, "packed_fp64", n), harvest._join(parts, "ref_fp64", n)
    if dep is None or ref is None: raise SystemExit(f"REFUSED: {key}: the parts do not cover images 0 to {n}")
    d = np.abs(dep - ref); p = dep.argmax(1); out = {"row": key, "record": bool(record), "network": params["network"], "tag": tag, "seed": seed, "images": n, "split": "development"}
    out["outputs"] = {"compared": int(dep.size), "differ": int((dep != ref).sum()), "max_abs_delta": float(d.max()), "classes_differ": int((p != ref.argmax(1)).sum()), "reference": "the network mapped without core limits (identity program of the run's IR at unbounded geometry), float64, same executor",
                      "digest": common.sha256_array(dep), "reference_digest": common.sha256_array(ref)}

    m = harvest.load_mapping(ses); platform = json.loads((work / "Model Configuration.platform_constraints_resolved.json").read_text()); passes = mapping_program_passes(m); b = period_rows(passes); plan = json.loads((common.ROWS.parent / "plan" / f"{tag}.json").read_text()); w = writes(passes, platform)
    rec = json.loads((work / "deployment_record.json").read_text()); s = rec["schedule"]; waves = s["wavefronts"]; loaded, levels, at = [], [], 0
    for g in waves:
        if g["first_pass"] != at: raise SystemExit(f"REFUSED: {key}: the groups of the record leave out pass {at}")
        at += g["passes"]; loaded.append(max(b["tiles"][g["first_pass"]: at])); levels.append(len(g["levels"]))
    for i in range(at, len(b["tiles"])): loaded.append(b["tiles"][i]); levels.append(1)
    bits = int(platform.get("activation_bits") or 4); need = max(-(-g["onchip_peak_live_elements"] * bits // 8) for g in waves); sl = (392, 7)
    c = {"passes": [s["pass_count"], e["passes_per_run"], int(sl[0])], "writing passes per batch": [w["writing_passes_per_batch"], e["writing_passes_per_batch"], int(sl[1])], "passes that load weights": [s["reprogram_passes"], e["loading_passes"]],
         "cores declared": [ses["declared_count"], e["declared_cores"], 169], "cores loaded per group": [loaded, e["tiles_loaded_per_group"]], "levels per group": [levels, e["levels_per_group"]], "buffer need (B)": [need, e["buffer_need_B"]],
         "cores of each pass": [b["tiles"], plan["rows"]["tiles"]], "cells of each pass": [b["cells"], plan["rows"]["cells"]], "cores written in each pass": [b["written"], plan["rows"]["written"]], "bytes written per batch": [w["written_bytes_per_batch"], plan["writes"]["written_bytes_per_batch"]]}
    out["program"] = {k: {"built": v[0], "plan": v[1], "equal": all(x == v[0] for x in v[1:])} if len(json.dumps(v[0])) < 80 else {"built_sha256": common.sha256_bytes(json.dumps(v[0]).encode()), "plan_sha256": common.sha256_bytes(json.dumps(v[1]).encode()), "equal": v[0] == v[1]} for k, v in c.items()}
    price = {K: plan["price"][f"study|{'undeclared' if w['writing_passes_per_batch'] == 0 else 'one'}|{K}"]["t_us"][1] / 1e3 for K in (64, 16, 1)}
    out["time_ms"] = {str(K): {"plan priced on this tree": v, "price of dram_interface": IFACE[f"study|one|{K}"]["t_us"][1] / 1e3, "equal": abs(v - IFACE[f"study|one|{K}"]["t_us"][1] / 1e3) < 1e-9} for K, v in price.items()}
    out["program_equals_the_plan"] = all(v["equal"] for v in out["program"].values()) and all(v["equal"] for v in out["time_ms"].values())

    st = {q["name"]: json.loads(q["detail"]) | {"passed": q["passed"]} for q in rec["accuracy"]["certificates"] if q["backend"] == "static"}; full = json.loads((work / "static_program_check.json").read_text())
    out["static_check"] = {k.replace("static_program_check_", ""): {"verdict": v.get("verdict"), "verified_for_every_input": bool(v["passed"]) and str(v.get("verdict", "")).startswith("verified for every input against the IR at unbounded geometry"), "failures": v.get("failures")} for k, v in st.items()}
    hc = harvest.host_condition(rec); out["host_condition"] = {k: hc.get(k) for k in ("status", "program_host_ops")}

    out["deployment_correct"] = int((p == y).sum()); t = common.ROWS.parent / "training_code" / f"{tag}_s{seed}.json"; out["training_record_correct"] = params["training_count"]
    if t.is_file():
        tc = json.loads(t.read_text()); p32, p64, yt = (np.load(t.parent / f"{tag}_s{seed}.{q}.npy")[:n] for q in ("pred32", "pred64", "labels"))
        if tc["checkpoint_sha256"] != params["checkpoint_sha256"] or not np.array_equal(yt, y): raise SystemExit("REFUSED: the training code read another network or other images")
        out["training_code_correct"] = int((p32 == y).sum()); out["training_code_correct_float64"] = int((p64 == y).sum()); out["agree_with_training_code"] = int((p == p32).sum()); out["agree_with_training_code_float64"] = int((p == p64).sum())
    res = json.loads((row / "result.json").read_text())
    out["driver"] = {"K9_correct": res["K9"]["correct"], "K6_int64_reference": res.get("K6") and {k: res["K6"].get(k) for k in ("samples", "mismatched_outputs", "passed", "refused")}, "K11_document": res["K11"]["passed"], "K14_census_difference": (res.get("K14") or {}).get("difference"), "no_weight_update": (res.get("no_update") or {}).get("passed"),
                                   "K4": res["K4_K5_pipeline"].get("K4_value_parity_gate"), "K5": res["K4_K5_pipeline"].get("K5_value_twin_certificate"), "K3": (res.get("K3") or {}).get("passed")}
    out.update(checkpoint=params["checkpoint"], checkpoint_sha256=params["checkpoint_sha256"], document=params["document"], document_sha256=params["document_sha256"], tree=state, session_s=round(ses["wall_s"]), session_peak_gb=round(ses["peak_rss_kb"] / 1e6, 1),
               program_file=str(work / "hybrid_mapping.pickle"), program_sha256=common.sha256_file(work / "hybrid_mapping.pickle"), reference_file=str(work / "Soft Core Mapping.ir_graph_unbounded.pickle"), reference_sha256=common.sha256_file(work / "Soft Core Mapping.ir_graph_unbounded.pickle"), config_sha256=ses["config_sha256"], row_folder=str(row))
    d_ = out.get("driver") or {}
    out["conditions"] = {"program equals the plan of Table VI": out["program_equals_the_plan"], "Theorem 1 verified for every input": out["static_check"]["theorem1"]["verified_for_every_input"], "all 5,000 images": n == 5000, "0 outputs differ": out["outputs"]["differ"] == 0,
                         "Proposition 2 verified for every input": out["static_check"]["proposition2"]["verified_for_every_input"], "int64 reference equal": bool((d_.get("K6_int64_reference") or {}).get("passed"))}
    common.atomic_write_json(row / "b3.json", out); print(json.dumps({k: out.get(k) for k in ("row", "record", "images", "outputs", "conditions", "deployment_correct", "training_code_correct", "training_record_correct", "agree_with_training_code_float64")}, indent=1)); print({k: (v.get("built"), v["equal"]) for k, v in out["program"].items()}); print(out["static_check"]); return 0
