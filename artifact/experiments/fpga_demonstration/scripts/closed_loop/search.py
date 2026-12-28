""
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model

POW2 = [2 ** i for i in range(1, 11)]
UNITS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32]
CORES_PER_UNIT = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def layers_of(census):
    ""
    cores = {c["core"]: c for c in census["cores"]}
    by_lat = {}
    for c in census["cores"]:
        by_lat.setdefault(c["latency"], []).append(c["core"])
    samples = sorted({r["sample"] for r in census["pass_rows"]})
    rows = {(r["sample"], r["core"]): r for r in census["pass_rows"]}
    layers = []
    for lat in sorted(by_lat):
        ids = by_lat[lat]
        width = sum(cores[i]["used_neurons"] for i in ids)
        e_in = [rows[(s, ids[0])]["census"]["aer_spikes"] + rows[(s, ids[0])]["census"]["aer_trefs"] for s in samples]
        e_out = [sum(rows[(s, i)]["capture_events"] for i in ids) for s in samples]
        cen0 = rows[(samples[0], ids[0])]["census"]
        layers.append({"latency": lat, "width": width, "e_in": e_in, "e_out": e_out,
                       "tag_ops": cen0["tag_ops"], "wait_ops": cen0["wait_ops"], "wait_cycles": cen0["wait_cycles"],
                       "end_ops": cen0["end_ops"]})
    return layers, samples


def synthetic_census(layers, samples, a, n, w):
    ""
    cores, rows = [], []
    clear = 5 * n + 10
    prog = 5 * a * n * w // 32 + clear + 1
    cid = 0
    for L in layers:
        k = math.ceil(L["width"] / n)
        for j in range(k):
            share = min(n, L["width"] - j * n) / L["width"]
            cores.append({"core": cid, "neurons": n, "latency": L["latency"], "clear_prefix_words": clear,
                          "program_words": prog, "used_neurons": min(n, L["width"] - j * n)})
            for si, s in enumerate(samples):
                e_in = L["e_in"][si]
                cen = {"clear_prefix_words": clear, "tag_ops": L["tag_ops"], "aer_spikes": e_in, "aer_trefs": 0,
                       "wait_ops": L["wait_ops"], "wait_cycles": L["wait_cycles"], "end_ops": L["end_ops"]}
                words = clear + 2 * L["tag_ops"] + 3 * e_in + 2 * L["wait_ops"] + L["end_ops"]
                cen["words"] = words
                rows.append({"sample": s, "core": cid, "stimulus_words": words,
                             "capture_events": L["e_out"][si] * share, "census": cen})
            cid += 1
    return {"cores": cores, "pass_rows": rows, "pass_order": [c["core"] for c in cores]}


def evaluate(layers, samples, design, points):
    doc = synthetic_census(layers, samples, design["axons"], design["neurons"], design["weight_bits"])
    fit = model.fit_verdict(design, points)
    tim = model.timing_verdict(design, fit, points)
    res = model.deployment(doc, design, arm="resident", samples=set(samples), campaign_samples=64)
    return doc, fit, tim, res


def main():
    census_path, sweep_path, out_path = sys.argv[1:4]
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else os.path.basename(census_path)
    min_w = int(sys.argv[sys.argv.index("--min-weight-bits") + 1]) if "--min-weight-bits" in sys.argv else 8
    census = json.load(open(census_path))
    points = [p for p in json.load(open(sweep_path))["points"] if p.get("lut")]
    layers, samples = layers_of(census)
    samples = samples[:64]
    layers = [dict(L, e_in=L["e_in"][:64], e_out=L["e_out"][:64]) for L in layers]
    fanin = census.get("max_fanin_slots")
    readout = layers[-1]["width"]
    results = []
    for a, n, w, m in itertools.product(POW2, [p for p in POW2 if p <= 512], [2, 4, 8, 16], [8, 16]):
        why = []
        if fanin is not None and a - 1 < fanin:
            why.append(f"axons {a} - 1 < fan-in {fanin}")
        if w < min_w:
            why.append(f"cell {w} bits < the network's {min_w}")
        if m != 16:
            why.append("8-bit register: count ceiling 127 refuses the readout")
        if n < readout:
            why.append(f"readout of {readout} neurons spans cores")
        if why:
            continue
        ncores = sum(math.ceil(L["width"] / n) for L in layers)
        widest = max(math.ceil(L["width"] / n) for L in layers)
        for U in UNITS:
            if U > widest:
                continue
            NC = math.ceil(ncores / U)
            design = {"family": "gen", "axons": a, "neurons": n, "weight_bits": w, "membrane_bits": m,
                      "units": U, "cores_per_unit": NC}
            doc, fit, tim, res = evaluate(layers, samples, design, points)
            if not fit["fits"]:
                continue
            results.append({"design": design, "cores": ncores, "levels": len(layers),
                            "unit": fit["unit"], "total": fit["total"], "placement": fit["placement"],
                            "p_close": tim["p_close"], "closes": tim["closes"],
                            "device_ms": res["device_time_per_inference_s"] * 1e3,
                            "tpi_jetson_ms": res["time_per_inference_jetson_s"] * 1e3,
                            "tpi_server_ms": res["time_per_inference_server_s"] * 1e3,
                            "energy_jetson_mj": res["energy_per_inference_jetson_j"] * 1e3,
                            "energy_server_mj": res["card_energy_per_inference_server_j"] * 1e3})
    for key in ("tpi_jetson_ms", "tpi_server_ms"):
        ranked = sorted([r for r in results if r["closes"]], key=lambda r: (r[key], r["total"]["bram"], r["total"]["lut"]))
        print(f"== {name}: best by {key} (closing designs: {len(ranked)} of {len(results)} fitting)")
        for r in ranked[:8]:
            d = r["design"]
            print(f"  a{d['axons']} n{d['neurons']} w{d['weight_bits']} U{d['units']}xNC{d['cores_per_unit']} cores {r['cores']} "
                  f"LUT {r['total']['lut']:8.0f} BRAM {r['total']['bram']:6.1f} p {r['p_close']:.2f} | device {r['device_ms']:6.2f} "
                  f"jetson {r['tpi_jetson_ms']:6.2f} server {r['tpi_server_ms']:6.1f} ms")
    json.dump({"network": name, "layers": [{k: v for k, v in L.items() if k not in ("e_in", "e_out")} |
                                            {"e_in_mean": sum(L["e_in"]) / len(L["e_in"]),
                                             "e_out_mean": sum(L["e_out"]) / len(L["e_out"])} for L in layers],
               "fanin_slots": fanin, "results": results}, open(out_path, "w"))


if __name__ == "__main__":
    main()
