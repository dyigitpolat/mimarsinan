""
import json, sys; from pathlib import Path
E2 = "records/e2e/"; R = [r for r in json.loads(Path(sys.argv[1]).read_text()) if r["area"] <= 33.264 * (1 + 1e-9)]; keep = {}
KEY = lambda r: (r["arch"], r["chip"], r["cores"], r["arm"])
for r in R: keep.setdefault(KEY(r), dict(near=False, r=r))
for d in (0, 1):
    for m in "te":
        for e in range(3):
            best = {}
            for r in R: k = KEY(r)[:3] + (r["K"],); best[k] = min(best.get(k, 1e99), r[f"{m}{d}"][e])
            for r in R:
                if r[f"{m}{d}"][e] <= 1.05 * best[KEY(r)[:3] + (r["K"],)]: keep[KEY(r)]["near"] = True
def row(arm, tile):
    m, g = ("C1", "256x64") if tile == "study_compass" else ("C4", "128x64")
    if arm == "B5u": return f"{E2}routeb/rows_r20/{m}.T-INT.b.B5u.{g}/config.json"
    if "+P" in arm: return f"{E2}w48/own_pick/study_chips_pool_lane_644b4c3bc5d7/configs/{m}.T-INT.b.B5m.{g}.{'09355016cb113773' if m == 'C1' else '14c174baca48ea07'}.json"
    return f"{E2}routeb/rows_r20/{m}.T-INT.b.B5m.{g}/config.json"
jobs = []
for (a, c, n, arm), v in sorted(keep.items(), key=lambda x: (not x[1]["near"], x[0])):
    if not v["near"] and "near" in sys.argv: continue
    k = {} if arm == "B5u" else {"max_schedule_passes": 8192}
    if arm.startswith("pipe"): k["pipelined_multiplexing"] = True
    if "bufS" in arm: k["carry_buffer_bytes"] = 32768
    if arm.endswith("+B"): k["reduction_core_banks"] = True
    jobs.append(dict(id=len(jobs), arch=a, N=n, B=1, arm=arm, tile=c, axons=256 if c == "study_compass" else 128, neurons=64, row=row(arm, c), keys=k, variants=[["study", "undeclared"]] + ([["study", "one"], ["study", "eight"]] if v["r"]["written"] else []), expect=dict(P=v["r"]["passes"], written=v["r"]["written"], need=None)))
Path(sys.argv[2]).write_text(json.dumps(jobs, indent=0)); print(len(jobs), "of", len(keep), "designs")
