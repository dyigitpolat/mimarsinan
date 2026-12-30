""
import json, sys
from pathlib import Path
R = Path("records/revision"); J = lambda p: json.loads(Path(p).read_text()); L, seen = [], {}
B5L = "records/e2e/routeb/rows_r20/C1.T-INT.b.B5L.256x64/config.json"
def add(search, j, row, ax, ne, tile):
    if j["arch"] == "R18-w100": return
    k = json.dumps([j["arch"], row, ax, ne, tile, j["N"], j["keys"]], sort_keys=True); n = sum(1 for _v in j["variants"] for b in (1, 16, 64) if b % j.get("B", 1) == 0)
    if k not in seen: seen[k] = dict(id=len(L), arch=j["arch"], row=row, axons=ax, neurons=ne, tile=tile, N=j["N"], keys=j["keys"], searches=[], points=0, expect_passes=j["expect"]["P"] * (1 if search == "codesign" else j["B"])); L.append(seen[k])
    e = seen[k]; e["searches"].append(search); e["points"] += n
for j in J(R / "priced_results/out_rc3/jobs_t7.json"): add("codesign", j, j["row"], j["axons"], j["neurons"], j["tile"])
for f in ("priced_results/out_rc3/jobs_fronts.json", *(f"equal_area/out/jobs_{n}.json" for n in ("single", "multi", "multi40"))):
    for j in J(R / f): add("equal area", j, B5L, 256, 64, "study_compass")
L.sort(key=lambda r: r["arch"])
for i, r in enumerate(L): r["id"] = i
Path(sys.argv[1]).write_text(json.dumps(L, indent=0)); from collections import Counter; print(len(L), Counter(r["arch"] for r in L))
