""
import json, sys
from pathlib import Path
T = Path(__file__).resolve().parent.parent; R = json.loads((T / "out/requests.json").read_text()); P = {}
for r in R:
    f = T / f"out/price/{r['id']}.json"
    if not f.exists(): print("missing", r["id"], r["src"][0]); continue
    o = json.loads(f.read_text())
    if o.get("refusal") or o.get("error"): print("no plan", r["id"], r["src"], (o.get("refusal") or o.get("error"))[:300]); continue
    if not o["as_searched"]: print("NOT AS SEARCHED", r["id"], r["src"], o["passes"], r.get("expect_passes"))
    arm = "exp1" if r["driver"] == "exp1" else f"{Path(r['row']).parent.name}/{Path(r['row']).name}|bank={bool(r['keys'].get('reduction_core_banks'))}"
    k = (r["axons"], r["neurons"], o["digest"]); q = P.setdefault(k, dict(axons=r["axons"], neurons=r["neurons"], digest=o["digest"], passes=o["passes"], loading_passes=o["loading_passes"], widest_pass=o["widest_pass"], requests=[], documents=[], cores=[], slots=[], points=0, src=[]))
    q["requests"].append(r["id"]); q["src"] += r["src"]; q["documents"] = sorted(set(q["documents"]) | {arm}); q["cores"] = sorted(set(q["cores"]) | {r["N"]}); q["slots"] = sorted(set(q["slots"]) | {int(r["keys"].get("batch_pipeline_slots", 1))}); q["points"] += len(o["prices"])
L = sorted(P.values(), key=lambda q: (q["axons"] * q["neurons"], q["slots"], q["requests"][0]))
for i, q in enumerate(L): q["plan"] = i
Path(sys.argv[1]).write_text(json.dumps(L, indent=0)); from collections import Counter
print(len(L), "distinct plans of", len(R), "requests,", sum(q["points"] for q in L), "priced points", Counter((q["axons"], q["neurons"], tuple(q["slots"])) for q in L)); print(Counter(len(q["documents"]) for q in L), Counter(s.split(":")[0] for q in L for s in q["src"]))
