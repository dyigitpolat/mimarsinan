""
import csv
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model

F = model.CONSTANTS["clock_hz"]["value"]


def spread_outcome(rep):
    samples = rep["samples"]
    levels = {}
    for r in rep["pass_rows"]:
        levels.setdefault(r["level"], {}).setdefault(r["unit"], 0)
        levels[r["level"]][r["unit"]] += r["device_cycles"]
    device_s = sum(max(u.values()) for u in levels.values()) / len(samples) / F
    certs = rep.get("certificates") or []
    return {"samples": len(samples), "device_ms": device_s * 1e3, "tpi_ms": rep["time_per_inference_s"] * 1e3,
            "certificates": f"{rep.get('certificates_passed', sum(1 for c in certs if c.get('passed')))} of "
                            f"{len(certs) if isinstance(certs, list) else certs}",
            "readouts": f"{rep.get('readouts_matching_frozen')} of {len(samples)}",
            "accuracy": rep.get("accuracy"), "passed": rep.get("passed"),
            "per_core_cycles_median": {str(c): st.median([r["device_cycles"] for r in rep["pass_rows"] if r["core"] == c])
                                       for c in sorted({r["core"] for r in rep["pass_rows"]})}}


def executor_outcome(folder):
    rep = json.load(open(os.path.join(folder, "deployment_report.json")))
    rows = list(csv.DictReader(open(os.path.join(folder, "deployment_samples.tsv")), delimiter="\t"))
    samples = sorted({int(r["sample"]) for r in rows})
    cyc = sum(int(r["device_cycles"]) for r in rows) / len(samples)
    passes = sum(float(r["pass_total_s"]) for r in rows) / len(samples)
    prog = sum(float(c.get("core_program_s", 0.0)) for c in rep.get("per_core", []) or []) / len(samples)
    certs = rep.get("certificates") or []
    readout = rep.get("readout") or []
    out = {"samples": len(samples), "device_ms": cyc / F * 1e3, "tpi_ms": (passes + prog) * 1e3,
           "certificates": f"{sum(1 for c in certs if c.get('passed'))} of {len(certs)}",
           "readouts": f"{sum(1 for r in readout if r.get('matches_frozen'))} of {len(readout)}",
           "accuracy": rep.get("accuracy"), "passed": rep.get("passed"),
           "per_core_cycles_median": {}}
    by = {}
    for r in rows:
        by.setdefault(r["core"], []).append(int(r["device_cycles"]))
    out["per_core_cycles_median"] = {k: st.median(v) for k, v in sorted(by.items())}
    walls = rep.get("walls") or {}
    if walls.get("passes") and len(rows) < int(walls["passes"]):


        out["tsv_incomplete"] = f"{len(rows)} TSV rows for {walls['passes']} passes"
        out["tpi_ms"] = (float(walls["sample_total_s"]["total"]) / len(samples) + prog) * 1e3
        out["device_ms"] = None
    loop = rep.get("loop") or {}
    if loop.get("inferences") and loop.get("wall_s"):
        out["loop_tpi_ms"] = 1e3 * float(loop["wall_s"]) / float(loop["inferences"])
        out["loop_device_ms"] = 1e3 * float(loop.get("device_cycles", 0)) / float(loop["inferences"]) / F
        out["loop_inferences"] = loop["inferences"]
        out["loop_certificates"] = f"{loop.get('certificates', 0) - loop.get('certificates_failed', 0)} of {loop.get('certificates')}"
    return out


def main():
    cfg = json.load(open(sys.argv[1]))
    preds = json.load(open(cfg["predictions"])) if cfg.get("predictions") else {"entries": []}
    byid = {e["id"]: e for e in preds["entries"]}
    out = []
    for run in cfg["runs"]:
        paths = glob.glob(run["report"])
        if not paths:
            continue
        if run["kind"] == "spread":
            rep = json.load(open(paths[0]))
            meas = spread_outcome(rep)
            arm = rep.get("arm")
            samples = set(rep["samples"])
        else:
            meas = executor_outcome(os.path.dirname(paths[0]))
            arm = run.get("arm", "resident")
            samples = None
        doc = json.load(open(os.path.join(cfg["census_dir"], run["census"] + ".json")))
        if samples is None:
            samples = set(sorted({r["sample"] for r in doc["pass_rows"]})[:meas["samples"]])
        design = dict(run["design"], units=run.get("K", run["design"].get("units", 1)))
        now = model.deployment(doc, design, arm=arm, samples=samples, campaign_samples=len(samples))
        if meas.get("loop_tpi_ms"):
            meas["tpi_ms_campaign"] = meas["tpi_ms"]
            meas["tpi_ms"] = meas["loop_tpi_ms"]
            meas["device_ms"] = meas["loop_device_ms"]
        row = {"label": run["label"], "design_name": run.get("design_name"), "network": run["census"], "K": design["units"],
               "arm": arm, "source": paths[0], **{f"measured_{k}": v for k, v in meas.items()},
               "model_now_device_ms": now["device_time_per_inference_s"] * 1e3,
               "model_now_tpi_server_ms": now["time_per_inference_server_s"] * 1e3,
               "model_now_tpi_jetson_ms": now["time_per_inference_jetson_s"] * 1e3}
        row["err_model_now_device"] = (row["model_now_device_ms"] / meas["device_ms"] - 1) if meas.get("device_ms") else None
        row["err_model_now_tpi"] = row["model_now_tpi_server_ms"] / meas["tpi_ms"] - 1
        pid = run.get("prediction_id")
        if pid and pid in byid:
            p = byid[pid]["predicted"]
            row["predicted_at"] = byid[pid]["made_at"]
            if "spread_resident_by_units_K" in p and arm == "resident":
                k = p["spread_resident_by_units_K"].get(str(design["units"]))
                if k:
                    row["pred_device_ms"] = k["device_time_per_inference_ms"]
                    row["pred_tpi_ms"] = k["time_per_inference_ms_server_host_measured_law"]
                    row["pred_tpi_jetson_ms"] = k["time_per_inference_ms_jetson_host_toolchain_law"]
            elif "as_run_at_full_units" in p and arm == "as_run" and design["units"] == byid[pid]["design"]["units"]:
                row["pred_device_ms"] = p["as_run_at_full_units"]["device_time_per_inference_ms"]
                row["pred_tpi_ms"] = p["as_run_at_full_units"]["time_per_inference_ms_server_host_measured_law"]
            elif "device_time_per_inference_ms" in p:
                row["pred_device_ms"] = p["device_time_per_inference_ms"].get(arm)
                row["pred_tpi_ms"] = p["time_per_inference_ms_server_host_measured_law"].get(arm)
            if row.get("pred_device_ms") and meas.get("device_ms"):
                row["err_pred_device"] = row["pred_device_ms"] / meas["device_ms"] - 1
            if row.get("pred_tpi_ms"):
                row["err_pred_tpi"] = row["pred_tpi_ms"] / meas["tpi_ms"] - 1
        out.append(row)
        print(f"{row['label']:45s} K{row['K']:<2d} {arm:8s} device meas {meas['device_ms'] or float('nan'):8.3f} model {row['model_now_device_ms']:8.3f} "
              f"({(row['err_model_now_device'] or float('nan')):+.2%}) | tpi meas {meas['tpi_ms']:7.1f} model {row['model_now_tpi_server_ms']:7.1f} "
              f"({row['err_model_now_tpi']:+.1%}) | certs {meas['certificates']} readouts {meas['readouts']}")
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
