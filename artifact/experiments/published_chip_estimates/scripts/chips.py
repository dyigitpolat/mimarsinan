""
import json, sys; from pathlib import Path
O = Path(sys.argv[1]); out = {}; det = {}
def read(n):
    f = O / f"cv7/{n}.json"
    if not f.exists(): return None
    d = json.loads(f.read_text())
    if d.get("refusal"): return dict(refusal=d["refusal"])
    p = {**d["terms"]["program"], **d["terms"]["no_host"]}; b = max(d["slots"], 1); m = d["measured"]; c, l, e, w = p["e2e_latency_s"], d["terms"]["period"]["latency_write_exposed_s"], p["energy_per_inference_mj"], p["energy_programming_mj"]
    return dict(passes=d["passes"], writing=d["written_passes"], time_s=c[1] + l[1] / b, compute_s=c[1], energy_uJ=e[1] * 1e3, writes_uJ=w[1] * 1e3 / b, measured_s=m["s_per_image"], measured_uJ=m["uj_per_image"], images_per_s=1 / (c[1] + l[1] / b), description_sha256=d["description_sha256"], readings_written=d["readings_written"])
R = {k: read(n) for k, n in (("jia21_cnn", "cnn16"), ("jia21_r50", "resnet50"), ("jia20_4b", "cnn4b"), ("jia20_1b", "cnn1b"), ("jia21_cnn_16_inputs", "cnn16_16inputs"))}; four = read("cnn1b_4")
for k, r in R.items():
    if not r or "refusal" in r: det[k] = r; continue
    e = r["energy_uJ"]
    if k == "jia20_1b" and four: e = r["energy_uJ"] - (four["energy_uJ"] - r["energy_uJ"]) / 2; r["energy_at_one_bit_uJ"] = e
    det[k] = dict(r, time_ratio=r["time_s"] / r["measured_s"], energy_ratio=(e + r["writes_uJ"]) / r["measured_uJ"], energy_ratio_without_writes=e / r["measured_uJ"], time_ratio_compute_only=r["compute_s"] / r["measured_s"]); out[k] = dict(time=round(det[k]["time_ratio"], 3), energy=round(det[k]["energy_ratio"], 3))
L = json.loads((O / "loihi.json").read_text()) if (O / "loihi.json").exists() else {}
if L: out["loihi"] = dict(time=round(L["latency_s_over_measured"][1], 3), energy=round(L["energy_mj_over_measured"][1], 3))
main = [det[k] for k in ("jia21_cnn", "jia21_r50", "jia20_4b", "jia20_1b") if det.get(k) and "time_ratio" in det[k]]
span = dict(time=[min(x["time_ratio"] for x in main), max(x["time_ratio"] for x in main)], energy=[min(x["energy_ratio"] for x in main), max(x["energy_ratio"] for x in main)]) if main else None
(O / "chips.json").write_text(json.dumps(out, indent=1)); (O / "cv7.json").write_text(json.dumps(dict(record=False, rows=det, span=span, chips=len(main)), indent=1)); print(out, span)
