""
import json, sys, glob
from pathlib import Path
P = "records/frozen/rr_pricing_t1_20261120T232612/e2e/w48/own_pick/study_chips_644b4c3bc5d7/parts"
MAIN = ("B5u", "B5m@8192", "pipe", "pipe+bufS", "B5m@8192+P", "pipe+P", "pipe+bufS+P", "B5m@8192+P+B", "pipe+P+B", "pipe+bufS+P+B")
DEV = {1: dict(rest=.039, act=.1421, ts=1 / 4.5e9), 8: dict(rest=.312, act=.9562, ts=1 / 36e9)}
def with_devices(t, e, st, C, W, n):
    ""
    d = DEV[n]; dt = C * d["ts"]; b = (C + W) * d["ts"]; t2 = t + dt; return t2, e + (st / t * dt if st is not None else 0) + 1e3 * (d["rest"] * max(t2 - b, 0) + d["act"] * b)
rows = []
for f in sorted(glob.glob(P + "/*.json")):
    d = json.load(open(f))
    if d["arm"] not in MAIN: continue
    chip = "study_compass" if d["geometry"] == "256x64" else "study_isaac_like"; v = f"{chip}:declared_read+edge_host"; fx = (d.get("fixed_area_mm2_by_variant") or {}).get(v) or d["fixed_area_mm2"][chip]
    for r in d["rows"]:
        if r.get("refusal"): continue
        for K in (1, 16, 64):
            x = r.get(f"{v}|K{K}")
            if not x or not x.get("time_s") or not x.get("energy_mj"): continue
            s = x["store_traffic"]; C = (s["carry_in_bytes"] or 0) + (s["carry_out_bytes"] or 0); W = s["write_payload_bytes"] or 0; wr = x["written_passes"] > 0; q = dict(arch=d["arch"], chip=chip, cores=r["cores"], arm=d["arm"], K=K, passes=x["passes"], written=x["written_passes"], C=C, W=W, area=x["area_mm2"][1] - fx[1], t0=x["time_s"], e0=x["energy_mj"])
            for n in (1, 8):
                te = [with_devices(t, e, st, C, W, n) if wr else (t, e) for t, e, st in zip(x["time_s"], x["energy_mj"], x["parts_mj"]["energy_static_mj"])]; q[f"t{n}"], q[f"e{n}"] = [a for a, _ in te], [b for _, b in te]
            rows.append(q)
json.dump(rows, open(sys.argv[1], "w")); print(len(rows), "rows", len({r["arch"] for r in rows}), "shapes", sorted({r["area"] / r["cores"] for r in rows})[:4])
