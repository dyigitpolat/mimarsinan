""
import json, sys; sys.path.insert(0, "records/refinement/concurrent_writes/scripts"); from choose import rule, rows
from pathlib import Path
OV, SH = Path("records/refinement/concurrent_writes"), Path("records/refinement/barrier_elimination"); OLD = json.load(open(OV / "out/rule_shared.json")); NAMES = {"half": "ResNet-18 x1/2, single load", "near": "ResNet-18 (64, 128, 128, 256), single load", "fill": "ResNet-10 (128, 224, 256, 256), single load", "big": "ResNet-18 x1 on 740 cores, single load", "x07": "ResNet-18 x1/sqrt2, multi-pass", "x1": "ResNet-18 x1, multi-pass"}
T = {n: dict(name=NAMES[n], batches={}) for n in NAMES}; ARCH = {"x07": "R18-w071", "x1": "R18-w100"}
def detail(p, a, K):
    q = json.load(open(OV / f"out/plans/price/{p['plan']}.json")); v = q["k"][f"study|one|{K}"]; j = next(j for j in json.load(open(OV / f"out/plans/jobs_{a}_N242.json")) if j["id"] == p["plan"]); t = v["terms"]; Q = v["quantities"]
    return dict(p, passes=Q["pass_count"], barriers=Q["sync_count"], loads=v["written"], written_B=v["write_B"], moved_B=Q["carry_in_bytes"] + Q["carry_out_bytes"], writes_beyond_us=t["latency_write_exposed_s"]["nominal"] * 1e6, group_ends=j["keys"]["wavefront_group_ends"], copies=j["keys"]["layer_copies"]["copies"])
for n in NAMES:
    for K in (1, 16, 64, 128, 256):
        old = OLD[n].get(str(K)) or (OLD[n]["64"] if n not in ARCH else None)
        if n in ARCH: r = rows(json.load(open(OV / f"out/plans/jobs_{ARCH[n]}_N242.json")), OV / "out/plans/price")[K]; c, l = rule(r); T[n]["batches"][K] = dict(chosen=detail(c, ARCH[n], K), least_time=detail(l, ARCH[n], K), without_overlap=old and old["chosen"], plans=len(r))
        else: T[n]["batches"][K] = dict(old)
for n in NAMES:
    for K, b in T[n]["batches"].items():
        for w in ("chosen", "least_time"): b[w] = dict(b[w], to_ResNet10=[b[w][x] / T["fill"]["batches"][K]["chosen"][x] for x in ("time_us", "energy_uJ")], to_near=[b[w][x] / T["near"]["batches"][K]["chosen"][x] for x in ("time_us", "energy_uJ")])
json.dump(dict(rule="least energy among the plans within 0.5% of the least time, one rule for every design and batch", designs=T), open(OV / "table.json", "w"), indent=1)
for n in NAMES:
    for K, b in T[n]["batches"].items(): c, l = b["chosen"], b["least_time"]; print(f"{n:5s} K{K:3d} chosen {c['time_us']:8.2f} us {c['energy_uJ']:8.2f} uJ | least time {l['time_us']:8.2f} {l['energy_uJ']:8.2f} | to ResNet-10 {c['to_ResNet10'][0]:.3f} {c['to_ResNet10'][1]:.3f} near {c['to_near'][0]:.3f} {c['to_near'][1]:.3f}" + (f" | without overlap {b['without_overlap']['time_us']:.2f} {b['without_overlap']['energy_uJ']:.2f}" if b.get("without_overlap") else ""))
