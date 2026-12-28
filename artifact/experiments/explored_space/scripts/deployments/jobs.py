""
import json
from pathlib import Path
plans = json.loads((Path(__file__).resolve().parent.parent / "exploration" / "out" / "exp1.json").read_text())["v5_plans"]
COST = {("C1", "shared"): (2400, 12), ("C1", "turn"): (4200, 16), ("ViT", "shared"): (700, 8), ("S1", "shared"): (7200, 28), ("S1", "turn"): (12000, 48)}
jobs = [{"id": f"digests_{n}", "argv": ["digests.py", n], "est_s": s, "mem_gb": 6} for n, s in (("ViT", 60), ("C1", 240), ("S1", 900))]
for p in plans:
    est, mem = COST[(p["network"], p["order"])]; n = min(p["cores"])
    jobs.append({"id": f"{p['network']}_{n}_{p['order']}", "argv": ["plan_job.py", p["network"], str(n), p["order"], p["plan"]], "est_s": est, "mem_gb": mem, "covers_cores": p["cores"]})
assert len(jobs) == 21 and len({j["id"] for j in jobs}) == 21
print(json.dumps(jobs, indent=1))
