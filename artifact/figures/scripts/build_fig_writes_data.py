""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--n5", default=ROOT / "throughput/n5/out/slots.json", type=Path)
ap.add_argument("--bounds", default=ROOT / "priced_results/out/fig_chipprops_b.json", type=Path)
ap.add_argument("--rehearsal", action="store_true")
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_writes.json", type=Path)
a = ap.parse_args()
source = lambda p: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
N, B = json.loads(a.n5.read_text()), json.loads(a.bounds.read_text())
open_ = []
if N["format"] != "n5-slots/1" or not N["record"] or N["problems"] or len(N["states"]) != 1:
    open_.append(f"{a.n5}: record {N['record']}, {len(N['problems'])} problems {N['problems'][:2]}, {len(N['states'])} code states")
if (a.bounds.parent / "NOT_A_RECORD").exists():
    open_.append(f"{a.bounds.parent}: NOT_A_RECORD")


trained = lambda n: "with error" if n.startswith("tuned.") else "as trained"
seed = lambda n: 0 if n == "deployed" else int(n.rsplit(".s", 1)[1])
points = [{"chip": f["curve"], "training": trained(f["network"]), "seed": seed(f["network"]), "copies": f["written_copies"], "plan": f["plan"], "passes": f["passes"],
           "writing_passes": f["writing_passes"], "mean": f["mean"], "se": f["se"]} for f in N["figure"] if f["curve"] in ("neurram", "hermes_64")]
want = {(c, t, 0, k) for c in ("neurram", "hermes_64") for t in ("as trained", "with error") for k in ("one", "each position")}
missing = sorted(want - {(p["chip"], p["training"], p["seed"], p["copies"]) for p in points})
if missing:
    open_.append(f"no reading of {missing}")
if open_ and not a.rehearsal:
    raise SystemExit("REFUSED, not the data of record:\n  " + "\n  ".join(open_))
ideal = {f"{seed(n)}": v["ideal"] for n, v in N["values"].items() if trained(n) == "as trained" and v["ideal"]}

series = []
for s in B["series"]:
    i = 1
    series.append({"label": s["label"], "x_w": s["x_w"], "cores": s["cores"], "x": s["x"], "endurance": s["endurance_nominal"],
                   "endurance_band": [s["endurance_high_end"], s["endurance_low_end"]], "rate": None if s["rate"][0] is None else s["rate"],
                   "at_design": {"endurance": s["endurance_at_x"], "endurance_census": s["endurance_census"], "rate": s["rate_at_x"][i],
                                 "least_batch_rate": s["rate_at_x"][i] and math.ceil(s["rate_at_x"][i]), "time_without_writes_s": s["time_without_writes_s"][i]}})
out = {"name": "fig_writes", "rehearsal": open_, "sources": {"n5": source(a.n5), "bounds": source(a.bounds)}, "points": points, "ideal_as_trained": ideal,
       "rate_per_s": B["rate_per_s"], "service_life_h": B["service_life_h"], "bounds": series}
a.out.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", a.out, *(["REHEARSAL"] + open_ if open_ else ["record"]), sep="\n  ")
for p in sorted(points, key=lambda p: (p["chip"], p["training"], p["copies"], p["seed"], p["writing_passes"])):
    print(f"{p['chip']:10s}{p['training']:11s}{p['copies']:14s} seed {p['seed']} {p['plan']:4s} writing {p['writing_passes']:4d}  {p['mean']:.2f}")
for s in series:
    print(s["label"], round(s["x_w"], 2), s["at_design"])
