""
import json, sys
from pathlib import Path
A, B = Path(sys.argv[1]), Path(sys.argv[2]); jobs = [j["id"] for j in json.loads((Path(__file__).parent / "jobs.json").read_text())]; out = {"differ": {}, "missing": [], "equal": 0, "late": {}, "refused": {}}
SKIP = {"seconds", "late_operands"}
def walk(a, b, at=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in SKIP: yield from walk(a.get(k), b.get(k), f"{at}/{k}")
    elif json.loads(json.dumps(a)) != json.loads(json.dumps(b)): yield at, a, b
for j in jobs:
    fa, fb = A / f"{j}.json", B / f"{j}.json"
    if not (fa.exists() and fb.exists()): out["missing"].append(j); continue
    a, b = json.loads(fa.read_text()), json.loads(fb.read_text()); found = {}
    for r in (a, b):
        for k in ("worktree", "wall_s", "peak_gib"): r.pop(k, None)
    late = (a.get("shape") or {}).get("late_operands") or {}
    if late.get("not_ordered_by_the_records") or late.get("not_below_its_core"): out["late"][j] = late
    for k in ("refused",):
        if a.get(k) or (a.get("shape") or {}).get(k): out["refused"][j] = (a.get(k) or a["shape"][k])[:160]
    for at, x, y in walk(a, b): found[at] = [str(x)[:120], str(y)[:120]]
    if found: out["differ"][j] = found
    else: out["equal"] += 1
if len(sys.argv) > 3: Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
print("compared", out["equal"] + len(out["differ"]), "equal", out["equal"], "differ", len(out["differ"]), "missing", len(out["missing"]), "refused in both", len(out["refused"]))
print("networks with an operand read that the records do not order:", json.dumps(out["late"], indent=1))
for j, f in out["differ"].items(): print(j); [print("   ", k, v) for k, v in list(f.items())[:12]]
