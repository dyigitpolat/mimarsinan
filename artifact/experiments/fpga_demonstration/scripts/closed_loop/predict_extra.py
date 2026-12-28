""
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model
import search

DESIGNS = [
    ("wide_ce_nc4", {"family": "gen", "chip": "odin_wide_1024x256_mb16", "cores_per_unit": 4, "units": 1,
                     "axons": 1024, "neurons": 256, "weight_bits": 8}),
    ("small_ce_nc16", {"family": "gen", "chip": "odin_gen_1024x64_mb16", "cores_per_unit": 16, "units": 1,
                       "axons": 1024, "neurons": 64, "weight_bits": 8}),
    ("large_ce_nc2", {"family": "gen", "chip": "odin_gen_1024x512_mb16", "cores_per_unit": 2, "units": 1,
                      "axons": 1024, "neurons": 512, "weight_bits": 8}),
]


def main():
    pred_path, census_path, tag = sys.argv[1:4]
    preds = json.load(open(pred_path))
    census = json.load(open(census_path))
    layers, samples = search.layers_of(census)
    samples = samples[:64]
    layers = [dict(L, e_in=L["e_in"][:64], e_out=L["e_out"][:64]) for L in layers]
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    msha = hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.py"), "rb").read()).hexdigest()
    for name, design in DESIGNS:
        doc = search.synthetic_census(layers, samples, design["axons"], design["neurons"], design["weight_bits"])
        res = model.deployment(doc, design, arm="resident", samples=set(samples), campaign_samples=64)
        asr = model.deployment(doc, design, arm="as_run", samples=set(samples), campaign_samples=64)
        entry = {"id": f"w1-{name}-{tag}", "made_at": now, "kind": "wave 1 card session, a second network",
                 "design": design, "model": {"file": "scripts/model.py", "sha256": msha},
                 "mapping_source": {"kind": "model (output tiles of the census's layers)", "census": census_path},
                 "predicted": {
                     "passes_per_inference": res["passes_per_inference"],
                     "device_cycles_median_per_core_resident": res["device_cycles_median_per_core"],
                     "device_time_per_inference_ms": {"resident": res["device_time_per_inference_s"] * 1e3,
                                                      "as_run": asr["device_time_per_inference_s"] * 1e3},
                     "time_per_inference_ms_server_host_measured_law": {"resident": res["time_per_inference_server_s"] * 1e3,
                                                                        "as_run": asr["time_per_inference_server_s"] * 1e3},
                     "time_per_inference_ms_jetson_host_toolchain_law": {"resident": res["time_per_inference_jetson_s"] * 1e3}}}
        preds["entries"].append(entry)
        p = entry["predicted"]
        print(f"{name}: passes {p['passes_per_inference']} device {p['device_time_per_inference_ms']['resident']:.2f} ms "
              f"server {p['time_per_inference_ms_server_host_measured_law']['resident']:.1f} ms "
              f"jetson {p['time_per_inference_ms_jetson_host_toolchain_law']['resident']:.2f} ms")
    json.dump(preds, open(pred_path, "w"), indent=1)


if __name__ == "__main__":
    main()
