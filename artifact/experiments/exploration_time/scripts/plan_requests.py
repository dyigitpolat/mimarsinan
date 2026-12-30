""
import json
from pathlib import Path
T = Path(__file__).resolve().parent.parent; L = json.loads((T / "out/distinct.json").read_text()); R = {r["id"]: r for r in json.loads((T / "out/requests.json").read_text())}; out = []
for q in L:
    r = min((R[i] for i in q["requests"]), key=lambda r: (r["N"], r["id"])); p = json.loads((T / f"out/price/{r['id']}.json").read_text())
    ms = {R[i]["map"] for i in q["requests"]}
    if len(ms) > 1: print("one digest, several mappings:", q["plan"], q["digest"], ms)
    out.append({**{k: r[k] for k in ("id", "driver", "row", "axons", "neurons", "tile", "N", "keys", "map")}, "plan": q["plan"], "digest": q["digest"], "src": q["src"], "slots": max(q["slots"]), "requests": q["requests"], "facts": {k: p[k] for k in ("passes", "loading_passes", "widest_pass", "cells_loaded")}})
(T / "out/plan_requests.json").write_text(json.dumps(out, indent=0)); from collections import Counter; print(len(out), Counter(r["map"] for r in out))
