""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
smoke = "--smoke" in sys.argv; T = json.loads((HERE / "timing.json").read_text()) if (HERE / "timing.json").exists() else {}
ORDER = ("layerwise", "greedy", "genetic", "exact", "stationary"); jobs = []
def add(id, argv, mem, est, needs=(), reads=(), writes=(), cpu=1): jobs.append(dict(id=id, argv=["f4/" + argv[0], *argv[1:]], cpu=cpu, mem_gb=mem, est_s=T.get(id, est), needs=list(needs), reads=list(reads), writes=list(writes)))
R = "{OUT}/rows/"
cells = [("r18", c, B) for c in "ML" for B in ((1, 16) if smoke else (1, 16, 64))] + ([] if smoke else [("vgg", c, B) for c in "ML" for B in (1, 16)])
if smoke: cells = [("r18", "L", 1), ("r18", "L", 2)]
for net, chip, B in cells + ([] if smoke else [("r18", "L", 2)]):
    f = f"{R}plan_{net}_{chip}_{B}.json"; add(f"plan:{net}:{chip}:{B}", ["run.py", "plan", net, chip, str(B), f], 3 if net == "r18" else 10, 100 if net == "r18" else 400, writes=[f])
    if not smoke or B == 1:
        for n in (("genetic", "stationary") if smoke else ORDER):
            g = f"{R}price_{net}_{chip}_{B}_{n}.json"; add(f"price:{net}:{chip}:{B}:{n}", ["run.py", "price", net, chip, str(B), n, f, g], 4 if net == "r18" else 24, (130 if B == 1 else 300 if B < 64 else 1100) * (1 if net == "r18" else 5), [f"plan:{net}:{chip}:{B}"], [f], [g])
if not smoke:
    for s in ("base", "copies", "pipeline"):
        g = f"{R}step_r18_M_16_{s}.json"; add(f"step:r18:M:16:{s}", ["run.py", "step", "r18", "M", "16", s, g], 4, 420, writes=[g])

builds = [("L", 1, "stationary")] if smoke else [(c, 1, n) for c in "ML" for n in ORDER] + [("L", 2, "stationary")]
for chip, B, n in builds:
    f, g = f"{R}plan_r18_{chip}_{B}.json", f"{R}build_r18_{chip}_{B}_{n}.json"
    add(f"build:r18:{chip}:{B}:{n}", ["build.py", chip, str(B), n, f, g] + (["--size", "64", "--replan"] if smoke else []), 6 if smoke else 24 if B == 1 else 40, 300 if smoke else 1500 if B == 1 else 3000, [f"plan:r18:{chip}:{B}"], [f], [g])
Path(sys.argv[1]).write_text(json.dumps(dict(record=not smoke, programs=["f4/lib.py", "f4/run.py", "f4/fine.py", "f4/build.py"], jobs=jobs), indent=1)); print(len(jobs), "jobs,", round(sum(j["est_s"] * j["cpu"] for j in jobs) / 3600, 1), "CPU-hours")
