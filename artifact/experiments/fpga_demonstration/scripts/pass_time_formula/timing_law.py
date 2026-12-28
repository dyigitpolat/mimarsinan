""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

SWEEP = {"stock": 512, "wide": 256}


def census_of(report_path):
    report = json.load(open(report_path))
    return {(int(r["sample"]), int(r["core"])): r["census"] for r in report["pass_rows"]}


def card_rows(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        report_path = os.path.join(os.path.dirname(path), "deployment_report.json")
        if os.path.exists(report_path) and not json.load(open(report_path)).get("passed", False):
            continue
        for row in csv.DictReader(open(path), delimiter="\t"):
            rows.append({"campaign": os.path.basename(os.path.dirname(path)), "sample": int(row["sample"]),
                         "core": int(row["core"]), "device_cycles": int(row["device_cycles"]),
                         "stimulus_words": int(row["stimulus_words"]),
                         "capture_events": int(row["capture_events"])})
    return rows


def spread_rows(pattern, arm=None):
    rows = []
    for path in sorted(glob.glob(pattern)):
        report = json.load(open(path))
        if not report.get("passed", False):
            continue
        if arm is not None and report.get("arm") != arm:
            continue
        for r in report["pass_rows"]:
            rows.append({"campaign": os.path.basename(os.path.dirname(path)), "sample": int(r["sample"]),
                         "core": int(r["core"]), "device_cycles": int(r["device_cycles"]),
                         "stimulus_words": int(r["stimulus_words"]),
                         "capture_events": int(r["capture_events"]), "census": r["census"]})
    return rows


def features(row, census, kind):
    c = census
    clear_ops = c["clear_prefix_words"] // 4
    return {
        "e_in": c["aer_spikes"] + c["aer_trefs"], "e_out": row["capture_events"], "clear_ops": clear_ops,
        "wait_cycles": c["wait_cycles"], "words": c["words"], "sweep": SWEEP[kind], "time_steps": c["tag_ops"],
    }


def p_a(f):
    return f["words"] / 3.0 * f["sweep"] + f["wait_cycles"]


def law(f, k):


    constant = (k["c_pass"] + k["c_step"] * f["time_steps"]) if "c_step" in k else k["c0"]
    return (f["e_in"] * (f["sweep"] + k["h_in"]) + f["e_out"] * k["h_out"] + f["clear_ops"] * k["t_clear"]
            + f["wait_cycles"] + constant)


def main():
    config = json.load(open(sys.argv[1]))
    out = {"sets": {}, "constants": {}}
    for kind, cal in config["calibration"].items():
        census = census_of(cal["census"])
        rows = card_rows(cal["tsv"])
        X, y = [], []
        for row in rows:
            c = census[(row["sample"], row["core"])]
            assert row["stimulus_words"] == c["words"], (kind, row)
            f = features(row, c, kind)
            X.append([f["e_in"], f["e_out"], f["clear_ops"], 1.0])
            y.append(row["device_cycles"] - f["e_in"] * f["sweep"] - f["wait_cycles"])
        X, y = np.array(X, float), np.array(y, float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rank = int(np.linalg.matrix_rank(X))
        k = {"h_in": float(coef[0]), "h_out": float(coef[1]), "t_clear": float(coef[2]), "c0": float(coef[3]),
             "rank": rank, "passes": len(rows), "max_abs_residual_cycles": float(np.max(np.abs(X @ coef - y)))}
        if rank == 4:
            k.update({name: round(value) for name, value in k.items() if name in ("h_in", "h_out", "t_clear", "c0")})
        elif rank == 3 and len({int(row[2]) for row in X}) == 1:


            X3 = X[:, [0, 1, 3]]
            coef3, *_ = np.linalg.lstsq(X3, y, rcond=None)
            k.update({"h_in": round(float(coef3[0])), "h_out": round(float(coef3[1])), "t_clear": 0,
                      "c0": round(float(coef3[2])), "per_pass_constant_includes_clear": True,
                      "max_abs_residual_cycles": float(np.max(np.abs(X3 @ np.round(coef3) - y)))})
        if cal.get("as_run_tsv"):


            resident = {(r["sample"], r["core"]): r["device_cycles"] for r in rows}
            loads = sorted({r["device_cycles"] - resident[(r["sample"], r["core"])]
                            for r in card_rows(cal["as_run_tsv"]) if (r["sample"], r["core"]) in resident})
            k["as_run_load_values"] = loads
            if len(loads) == 1:
                k["as_run_load"] = loads[0]
        out["constants"][kind] = k
    for kind, extra in config.get("p_a_load", {}).items():
        out["constants"][kind]["p_a_load"] = extra
    for kind, refinement in config.get("refinements", {}).items():

        out.setdefault("refined_constants", {})[kind] = dict(out["constants"][kind], **refinement)
    for name, spec in config["sets"].items():
        kind = spec["kind"]
        k = out["refined_constants"][kind] if spec.get("law") == "refined" else out["constants"][kind]
        if spec.get("spread"):
            rows = spread_rows(spec["spread"], spec.get("arm", "resident"))
            census = None
        else:
            rows = card_rows(spec["tsv"])
            census = census_of(spec["census"])
        if not rows:
            continue
        arm = spec.get("arm", "resident")
        load = k.get("as_run_load", 0) if arm == "as_run" else 0
        errors_pa, errors_law, per_core = [], [], {}
        for row in rows:
            c = row["census"] if census is None else census[(row["sample"], row["core"])]
            assert row["stimulus_words"] == c["words"], (name, row)
            f = features(row, c, kind)
            meas = row["device_cycles"]
            e_pa = (p_a(f) + (k.get("p_a_load", 0) if arm == "as_run" else 0) - meas) / meas
            e_law = (law(f, k) + load - meas) / meas
            errors_pa.append(e_pa)
            errors_law.append(e_law)
            entry = per_core.setdefault(row["core"], {"pa": [], "law": [], "clear_ops": f["clear_ops"],
                                                      "e_in": [], "e_out": [], "meas": []})
            entry["pa"].append(e_pa)
            entry["law"].append(e_law)
            entry["e_in"].append(f["e_in"])
            entry["e_out"].append(f["e_out"])
            entry["meas"].append(meas)
        out["sets"][name] = {
            "kind": kind, "role": spec["role"], "arm": arm, "law": spec.get("law", "as solved"), "passes": len(rows),
            "campaigns": sorted({row["campaign"] for row in rows}),
            "p_a_error": {"min": min(errors_pa), "median": float(np.median(errors_pa)), "max": max(errors_pa)},
            "law_error": {"min": min(errors_law), "median": float(np.median(errors_law)), "max": max(errors_law),
                          "exact_passes": sum(1 for e in errors_law if e == 0.0)},
            "per_core": {str(core): {
                "passes": len(e["pa"]), "clear_ops": e["clear_ops"],
                "median_input_events": float(np.median(e["e_in"])),
                "median_output_spikes": float(np.median(e["e_out"])),
                "median_device_cycles": float(np.median(e["meas"])),
                "p_a_error_min": min(e["pa"]), "p_a_error_max": max(e["pa"]),
                "law_error_min": min(e["law"]), "law_error_max": max(e["law"])} for core, e in per_core.items()},
        }
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    for kind, k in out["constants"].items():
        print(f"constants {kind}: {k}")
    for name, s in out["sets"].items():
        print(f"{name:40s} {s['role']:11s} passes {s['passes']:6d}  P-A {s['p_a_error']['min']:+.4f}..{s['p_a_error']['max']:+.4f}"
              f"  law {s['law_error']['min']:+.6f}..{s['law_error']['max']:+.6f} exact {s['law_error']['exact_passes']}")


if __name__ == "__main__":
    main()
