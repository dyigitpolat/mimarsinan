""
from __future__ import annotations

import json
import os
import sys
from statistics import mean, median

CLOCK_HZ = 100e6
SWEEPS = {"stock": 512, "wide": 256}
SWEEP = 512
KIND = "stock"


def law_cycles(c, e_out, k):
    e_in = c["aer_spikes"] + c["aer_trefs"]
    constant = (k["c_pass"] + k["c_step"] * c["tag_ops"]) if "c_step" in k else k["c0"]
    return (e_in * (SWEEP + k["h_in"]) + e_out * k["h_out"] + (c["clear_prefix_words"] // 4) * k["t_clear"]
            + c["wait_cycles"] + constant)


def pa_cycles(c):
    return c["words"] / 3.0 * SWEEP + c["wait_cycles"]


def pa_load(k, program_words):
    ""
    if KIND == "wide":
        return float(program_words)
    return float((k or {}).get("p_a_load", 0))


def spread_table(path, k):
    r = json.load(open(path))
    samples = len(r["samples"])

    per = {}
    words_of = {int(c["core"]): int(c["program_words"]) for c in r["core_rows"]}
    for row in r["pass_rows"]:
        key = (row["level"], row["unit"])
        acc = per.setdefault(key, {"meas": 0, "pa": 0.0, "law": 0.0})
        acc["meas"] += row["device_cycles"]
        acc["pa"] += pa_cycles(row["census"]) + (pa_load(k, words_of[int(row["core"])]) if r["arm"] == "as_run" else 0)
        acc["law"] += (law_cycles(row["census"], row["capture_events"], k)
                       + (k.get("as_run_load", 0) if r["arm"] == "as_run" else 0)) if k else 0.0
    levels = sorted({lvl for lvl, _ in per})
    def crit(field):
        return sum(max(v[field] for (lvl, _u), v in per.items() if lvl == level) for level in levels)
    rounds = sum(row["rounds"] for row in r["level_rows"])
    out = {
        "bundle": r["bundle"], "units": r["slots"], "unit_names": r["unit_names"], "arm": r["arm"],
        "passes_per_inference": len(r["levels"]), "levels": len(r["level_rows"]),
        "passes_in_sequence": rounds,
        "certificates": len(r["certificates"]), "certificates_exact": r["certificates_passed"],
        "readouts": len(r["readout"]), "readouts_equal_golden": r["readouts_matching_frozen"],
        "correct": r["correct"], "samples": samples,
        "time_per_inference_ms": 1e3 * r["time_per_inference_s"],
        "parent_time_per_inference_ms": 1e3 * r["parent_time_per_inference_s"],
        "device_time_per_inference_ms": 1e3 * crit("meas") / CLOCK_HZ / samples,
        "estimate_pa_device_ms": 1e3 * crit("pa") / CLOCK_HZ / samples,
        "estimate_law_device_ms": (1e3 * crit("law") / CLOCK_HZ / samples) if k else None,
        "passed": r["passed"], "unit_exit_codes": r["unit_exit_codes"],
        "level_rows": [{key: row[key] for key in ("level", "cores", "units_busy", "rounds", "span_s",
                                                    "parent_wall_s")} for row in r["level_rows"]],
    }
    load = (k or {}).get("as_run_load", 0) if r["arm"] == "as_run" else 0
    exact = sum(1 for row in r["pass_rows"]
                if k and law_cycles(row["census"], row["capture_events"], k) + load == row["device_cycles"])
    out["law_exact_passes"] = exact
    out["passes_recorded"] = len(r["pass_rows"])
    return out


def units_table(path):
    r = json.load(open(path))
    if "per_cu" in r:
        units = r["compute_units"]
        loop = r.get("loop") or {}
        rows = r["per_cu"]
        certs = sum(row.get("certificates", 0) for row in rows)
        exact = sum(row.get("certificates_passed", 0) for row in rows)
        frozen = sum(row.get("readouts_matching_frozen", 0) for row in rows)
        reads = sum(row.get("samples", 0) for row in rows)
        names = [row["compute_unit"] for row in rows]
        loops = [row.get("loop") or {} for row in rows]
    else:
        units = 1
        loop = r.get("loop") or {}
        certs = len(r["certificates"])
        exact = sum(1 for c in r["certificates"] if c["passed"])
        frozen = sum(1 for row in r["readout"] if row["matches_frozen"])
        reads = len(r["readout"])
        names = [(r.get("compute_unit") or {}).get("name")]
        loops = [loop]
    inferences = sum(l.get("inferences", 0) for l in loops)
    loop_certs = sum(l.get("certificates", 0) for l in loops)
    loop_failed = sum(l.get("certificates_failed", 0) for l in loops)
    drift = sum(l.get("readouts_drifted", 0) for l in loops)
    if "per_cu" in r and loop:
        wall = loop.get("wall_s")
    else:
        wall = max((l.get("wall_s", 0.0) for l in loops), default=0.0)
    return {"units": units, "unit_names": names, "arm": (r.get("campaign") or {}).get("arm") or r.get("arm"),
            "certificates": certs, "certificates_exact": exact, "readouts": reads,
            "readouts_equal_golden": frozen, "loop_inferences": inferences, "loop_wall_s": wall,
            "loop_certificates": loop_certs, "loop_certificates_failed": loop_failed,
            "loop_readouts_drifted": drift,
            "rate_per_s": (inferences / wall) if wall else None,
            "time_per_inference_ms": (1e3 * wall / inferences) if inferences else None,
            "passed": r.get("passed")}


def power_by_phase(run):
    edges = {}
    for line in open(os.path.join(run, "phases.tsv")):
        parts = line.rstrip("\n").split("\t")
        if parts[0] == "phase":
            continue
        edges.setdefault(parts[0], {})[parts[1]] = float(parts[3])
    readings = []
    path = os.path.join(run, "power", "samples.jsonl")
    for line in open(path):
        doc = json.loads(line)
        if doc.get("ok") and "power_w" in doc and "t_mono" in doc:
            readings.append((doc["t_mono"], doc["power_w"]))
    out = {}
    for phase, e in edges.items():
        if "start" in e and "end" in e:
            values = [w for t, w in readings if e["start"] <= t <= e["end"]]
            if values:
                out[phase] = {"mean_w": mean(values), "median_w": median(values), "readings": len(values),
                              "min_w": min(values), "max_w": max(values), "seconds": e["end"] - e["start"]}
    return out


def main():
    run, out_path = sys.argv[1], sys.argv[2]
    global SWEEP, KIND
    k = None
    refined = False
    if len(sys.argv) > 4:
        refined = sys.argv[4].endswith(":refined")
        KIND = sys.argv[4].split(":")[0]
        SWEEP = SWEEPS[KIND]
    if len(sys.argv) > 3:
        doc = json.load(open(sys.argv[3]))
        k = doc["refined_constants"][KIND] if refined else doc["constants"][KIND]
    result = {"run": run, "spread": {}, "units": {}, "power": {}}
    for label in sorted(os.listdir(run)):
        sp = os.path.join(run, label, "spread_report.json")
        dp = os.path.join(run, label, "deployment_report.json")
        if os.path.exists(sp):
            result["spread"][label] = spread_table(sp, k)
        elif os.path.exists(dp):
            result["units"][label] = units_table(dp)
    try:
        result["power"] = power_by_phase(run)
    except FileNotFoundError:
        pass
    json.dump(result, open(out_path, "w"), indent=1)
    for label, s in result["spread"].items():
        print(f"{label:34s} K={s['units']:2d} seq={s['passes_in_sequence']:2d} certs {s['certificates_exact']}/{s['certificates']}"
              f" frozen {s['readouts_equal_golden']}/{s['readouts']} correct {s['correct']}"
              f" t/inf {s['time_per_inference_ms']:.2f} ms dev {s['device_time_per_inference_ms']:.2f}"
              f" P-A {s['estimate_pa_device_ms']:.2f} law {s['estimate_law_device_ms'] if s['estimate_law_device_ms'] is None else round(s['estimate_law_device_ms'], 3)}"
              f" exact {s['law_exact_passes']}/{s['passes_recorded']}")
    for label, u in result["units"].items():
        print(f"{label:34s} N={u['units']:2d} certs {u['certificates_exact']}/{u['certificates']} frozen "
              f"{u['readouts_equal_golden']}/{u['readouts']} loop {u['loop_inferences']} inf in {u['loop_wall_s']} s"
              f" rate {u['rate_per_s']} loop fails {u['loop_certificates_failed']}")
    for phase, p in result["power"].items():
        print(f"power {phase:34s} {p['mean_w']:.3f} W ({p['readings']} readings, {p['seconds']:.1f} s)")


if __name__ == "__main__":
    main()
