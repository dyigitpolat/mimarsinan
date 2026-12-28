""
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model
import search

CHIP = {"family": "gen", "chip": "odin_gen_512x16_mb16", "axons": 512, "neurons": 16, "weight_bits": 8,
        "membrane_bits": 16}
BUILDS = [("loop_n16_u16", {"units": 16, "cores_per_unit": 2}, [1, 2, 4, 8, 16]),
          ("loop_n16_u8", {"units": 8, "cores_per_unit": 4}, [1, 2, 4, 8])]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    pred_path, census_path, sweep_path, tag = sys.argv[1:5]
    real_path = sys.argv[5] if len(sys.argv) > 5 else None
    preds = json.load(open(pred_path))
    points = [p for p in json.load(open(sweep_path))["points"] if p.get("lut")]
    census = json.load(open(census_path))
    layers, samples = search.layers_of(census)
    samples = samples[:64]
    layers = [dict(L, e_in=L["e_in"][:64], e_out=L["e_out"][:64]) for L in layers]
    if real_path:
        doc = json.load(open(real_path))
        samples = sorted({r["sample"] for r in doc["pass_rows"]})[:64]
        mapping_source = {"kind": "toolchain export", "census": real_path, "bundle": doc.get("bundle"),
                          "bundle_self_hash": doc.get("bundle_self_hash")}
    else:
        doc = search.synthetic_census(layers, samples, CHIP["axons"], CHIP["neurons"], CHIP["weight_bits"])
        mapping_source = {"kind": "model (output tiles of the census's layers)", "census": census_path}
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    msha = sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.py"))
    for name, shape, ks in BUILDS:
        design = dict(CHIP, **shape)
        fit = model.fit_verdict(design, points)
        tim = model.timing_verdict(design, fit, points)
        per_k = {}
        for k in ks:
            d = dict(design, units=k)
            res = model.deployment(doc, d, arm="resident", samples=set(samples), campaign_samples=64)
            per_k[str(k)] = {
                "device_time_per_inference_ms": res["device_time_per_inference_s"] * 1e3,
                "time_per_inference_ms_server_host_measured_law": res["time_per_inference_server_s"] * 1e3,
                "time_per_inference_ms_jetson_host_toolchain_law": res["time_per_inference_jetson_s"] * 1e3,
                "card_energy_per_inference_j_server_host": res["card_energy_per_inference_server_j"],
                "energy_per_inference_j_jetson_host": res["energy_per_inference_jetson_j"]}
        asr = model.deployment(doc, design, arm="as_run", samples=set(samples), campaign_samples=64)
        res = model.deployment(doc, design, arm="resident", samples=set(samples), campaign_samples=64)
        entry = {
            "id": f"w2-{name}-{tag}", "made_at": now, "kind": "wave 2 build (closed loop) and its card session",
            "build": {"name": name, "state_when_predicted": "not yet submitted or queued; no report exists"},
            "design": design,
            "model": {"file": "scripts/model.py", "sha256": msha, "sweep_points_used": len(points),
                      "sweep_file_sha256": sha(sweep_path)},
            "mapping_source": mapping_source,
            "predicted": {
                "fit": {"fits": fit["fits"], "unit_lut": round(fit["unit"]["lut"]), "unit_ff": round(fit["unit"]["ff"]),
                        "unit_bram_tiles": fit["unit"]["bram"], "total": {k: round(v, 1) for k, v in fit["total"].items()},
                        "slr_placement": fit["placement"],
                        "device_utilization": {k: round(v, 4) for k, v in fit["device_utilization"].items()},
                        "lut_source": fit["lut_source"], "lut_band": "+-25% (n = 16 lies below the sweep's grid)"},
                "timing": tim,
                "passes_per_inference": res["passes_per_inference"], "levels": res["levels"],
                "device_cycles_median_per_core_resident": res["device_cycles_median_per_core"],
                "spread_resident_by_units_K": per_k,
                "as_run_at_full_units": {"time_per_inference_ms_server_host_measured_law": asr["time_per_inference_server_s"] * 1e3,
                                         "device_time_per_inference_ms": asr["device_time_per_inference_s"] * 1e3},
                "card_power_w": {"value": model.CONSTANTS["card_power_w"]["value"], "band": model.CONSTANTS["card_power_w"]["band"]},
            },
        }
        preds["entries"].append(entry)
        print(f"{name}: fits {fit['fits']} LUT {fit['total']['lut']:.0f} BRAM {fit['total']['bram']:.1f} close p={tim['p_close']} "
              f"passes {res['passes_per_inference']} | " + " ".join(
                  f"K{k}: dev {v['device_time_per_inference_ms']:.2f} srv {v['time_per_inference_ms_server_host_measured_law']:.1f} "
                  f"jet {v['time_per_inference_ms_jetson_host_toolchain_law']:.2f}" for k, v in per_k.items()))
    json.dump(preds, open(pred_path, "w"), indent=1)


if __name__ == "__main__":
    main()
