""
import json, sys, glob
from pathlib import Path
R = Path("records/revision"); J = lambda p: json.loads(Path(p).read_text()); L, seen = [], {}
B5L = "records/e2e/routeb/rows_r20/C1.T-INT.b.B5L.256x64/config.json"
def add(src, j, row, ax, ne, tile, variants, ks=(1, 16, 64), driver="k", **more):
    key = json.dumps([driver, row, ax, ne, tile, j["N"], j["keys"]], sort_keys=True)
    if key not in seen:
        seen[key] = dict(id=len(L), driver=driver, row=row, axons=ax, neurons=ne, tile=tile, N=j["N"], keys=j["keys"], B=j.get("B", 1), points=[], src=[], **more); L.append(seen[key])
    e = seen[key]; e["src"].append(src)
    for v in variants:
        for k in ks:
            if k % e["B"] == 0 and [*v, k] not in e["points"]: e["points"].append([*v, k])
for f in sorted(glob.glob(str(R / "exploration/out/results/designs/C1/generic_estimated_22nm/*.json"))):
    d = J(f)
    if not d.get("plan"): print("refused by the planner:", Path(f).stem, json.dumps(d.get("refusal"))[:400]); continue
    add(f"exploration:{Path(f).stem}", dict(N=d["cores"], keys={"order": d["order"]}), "exp1:C1", 256, 256, "generic_estimated_22nm", [["g22", "own"], ["g22", "ddr4"]], driver="exp1", expect_digest=d["plan"]["digest"], expect_passes=d["plan"]["passes"])
for j in J(R / "priced_results/out_rc3/jobs_t7.json"):
    if j["arch"] == "R18-w100": add(f"codesign:{j['id']}:{j['arm']}", j, j["row"], j["axons"], j["neurons"], j["tile"], j["variants"], expect_passes=j["expect"]["P"])
def area(name, path, price):
    for j in J(path):
        if j["arch"] != "R18-w100": continue
        add(f"{name}:{j['id']}", j, B5L, 256, 64, "study_compass", j["variants"], expect_passes=j["expect"]["P"] * j["B"], price=str(price / f"{j['id']}.json"))
area("equal area, 32 KB", R / "priced_results/out_rc3/jobs_fronts.json", R / "priced_results/out_rc3/fronts")
for n in ("single", "multi", "multi40"): area(f"equal area, 40 KB, {n}", R / f"equal_area/out/jobs_{n}.json", R / "equal_area/out/price")
for f in sorted(glob.glob(str(R / "dram_interface/out/jobs_*.json"))): area("fewer cores:" + Path(f).stem[5:], f, R / "dram_interface/price")
Path(sys.argv[1]).write_text(json.dumps(L, indent=0)); from collections import Counter
print(len(L), "requests", sum(len(e["points"]) for e in L), "points", Counter(e["src"][0].split(":")[0] for e in L))
