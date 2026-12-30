""
import json, re
from pathlib import Path
PB = Path("records/refinement/best_schedules"); J = lambda p: json.load(open(PB / p)); BAR = (0, 10, 113, 200, 465, 2000); bar = J("out/ov/final_bar.json"); row = lambda p, N: next(r["K"]["64"] for r in J(p)["rows"] if r["N"] == N)
def ts(d): return [x["t"] for L in d.values() for x in (L if isinstance(L, list) else [L]) if isinstance(x, dict)]
alone = {}
import sys; sys.path.insert(0, str(PB / "scripts")); import cross14
for b in BAR:
    x = cross14.recs(740, 64, b); t = min(r["t"] for r in x["ours"] if not r["stay"]); q = min(r["t"] for s in ("S1", "S2") for r in x[s]); alone[b] = dict(time_us=t, gain=q / t)
mixed = {}
for b in BAR: t = float(re.search(r"242 ([\d.]+) \(", open(PB / f"logs/mixo_{b}.txt").read()).group(1)); mixed[b] = dict(time_us=t, gain=t / bar[f"{b} ns|242 cores"]["sides"]["ours"]["strict"]["t"])
json.dump(dict(shared_barriers_alone_740=alone, mixed_per_partition_242=mixed), open(PB / "out/extra.json", "w"), indent=1); print(alone, mixed)
