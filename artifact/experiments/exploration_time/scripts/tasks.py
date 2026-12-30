""
import json, sys
from pathlib import Path
T = Path(__file__).resolve().parent.parent; b1, bs, br = map(int, sys.argv[1:4]); RUNS = "/work/exploration_time/runs"; REC = f"{RUNS}/record"; W = lambda n, t: (T / f"out/tasks_{n}.json").write_text(json.dumps(t, indent=0))
W("maps", [dict(name=f"map_{m['name']}", gb=12, s=500, argv=["scripts/job.py", "map", m["name"], f"{RUNS}/maps"]) for m in json.loads((T / "out/maps.json").read_text())])
R = json.loads((T / "out/requests.json").read_text()); ids = [r["id"] for r in R]; W("price", [dict(name=f"price_{i}", gb=14, s=300, argv=["scripts/price.py", f"{REC}/price", ",".join(map(str, ids[i::48]))]) for i in range(48)])
P = json.loads((T / "out/plan_requests.json").read_text()); one, slots = [], []
for r in P:
    n = r["facts"]["passes"]; k = r["slots"]; t = dict(name=f"plan_{r['id']}", gb=9 if k == 1 else round(9 + 58 * n / 16673), s=2000 + (0 if k == 1 else int(1.2 * n)), argv=["scripts/job.py", "plan", str(r["id"]), f"{REC}/plans", "--maps", f"{RUNS}/maps", "--batch", str(b1 if k == 1 else min(bs * k, 5000)), "--ref-batch", str(br), "--work", "/tmp/work"]); (one if k == 1 else slots).append(t)
one.append(dict(name="ref", gb=9, s=1500, argv=["scripts/job.py", "ref", "256x64_LEP_one_bank", f"{REC}/plans", "--maps", f"{RUNS}/maps", "--batch", str(br)])); W("one", one); W("slots", slots); W("plans", one + slots); print(len(one), "tasks with one input,", len(slots), "with several, GB", sum(t["gb"] for t in slots))
