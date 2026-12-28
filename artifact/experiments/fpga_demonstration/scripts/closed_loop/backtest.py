""
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model

CASES = [

    ("published K1 resident", "published", "run_session_05/B4_u7_published_k1_resident/spread_report.json",
     {"family": "stock", "cores_per_unit": 1, "units": 1, "axons": 256}),
    ("split12 K1 resident", "split_n12", "run_session_04/B1_u7_split12_k1_resident/spread_report.json",
     {"family": "stock", "cores_per_unit": 1, "units": 1, "axons": 256}),
    ("split12 K1 as run", "split_n12", "run_session_04/B1_u7_split12_k1_as_run/spread_report.json",
     {"family": "stock", "cores_per_unit": 1, "units": 1, "axons": 256}),
    ("wsplit64 on wide core K1 resident", "wsplit_n64", "run_session_03/W2_wide_split64_k1_resident/spread_report.json",
     {"family": "gen", "cores_per_unit": 1, "units": 1, "axons": 1024, "neurons": 256, "weight_bits": 8}),
    ("wsplit64 on wide core K1 as run", "wsplit_n64", "run_session_03/W2_wide_split64_k1_as_run/spread_report.json",
     {"family": "gen", "cores_per_unit": 1, "units": 1, "axons": 1024, "neurons": 256, "weight_bits": 8}),
]


def main():
    cdir, fdir, out = sys.argv[1:4]
    res = []
    for label, cname, pat, design in CASES:
        path = os.path.join(cdir, cname + ".json")
        reps = glob.glob(os.path.join(fdir, pat))
        if not os.path.exists(path) or not reps:
            print("skip", label)
            continue
        rep = json.load(open(reps[0]))
        doc = json.load(open(path))
        samples = set(rep["samples"])
        arm = rep["arm"]
        pred = model.deployment(doc, design, arm=arm, samples=samples, campaign_samples=len(samples))
        meas_cyc = {}
        for r in rep["pass_rows"]:
            meas_cyc.setdefault(str(r["core"]), []).append(r["device_cycles"])
        dev_meas = sum(sum(v) for v in meas_cyc.values()) / len(samples) / 1e8
        row = {"case": label, "arm": arm, "samples": len(samples),
               "device_time_pred_ms": pred["device_time_per_inference_s"] * 1e3, "device_time_meas_ms": dev_meas * 1e3,
               "tpi_server_pred_ms": pred["time_per_inference_server_s"] * 1e3,
               "tpi_meas_ms": rep["time_per_inference_s"] * 1e3,
               "core_cycles_pred_median": pred["device_cycles_median_per_core"],
               "core_cycles_meas_median": {k: st.median(v) for k, v in meas_cyc.items()}}
        row["device_err"] = row["device_time_pred_ms"] / row["device_time_meas_ms"] - 1
        row["tpi_err"] = row["tpi_server_pred_ms"] / row["tpi_meas_ms"] - 1
        res.append(row)
        print(f"{label:40s} device {row['device_time_pred_ms']:8.2f} vs {row['device_time_meas_ms']:8.2f} ms "
              f"({row['device_err']:+.4%})  tpi {row['tpi_server_pred_ms']:8.1f} vs {row['tpi_meas_ms']:8.1f} ms ({row['tpi_err']:+.1%})")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
