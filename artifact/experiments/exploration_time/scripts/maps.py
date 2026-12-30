""
import json
from pathlib import Path
T = Path(__file__).resolve().parent.parent; R = json.loads((T / "out/requests.json").read_text()); M = {}
def name(r):
    if r["driver"] == "exp1": return "256x256_25cores" if r["N"] == 25 else "256x256"
    d = json.loads(Path(r["row"]).read_text()); classes = "".join(d["platform_constraints"]["target_overrides"]["onchip_arithmetic"]["value"]["classes"]); pc = d["platform_constraints"]
    return f"{r['axons']}x{r['neurons']}_{classes}" + ("_one" if pc.get("position_multiplexing") else "_per_position") + ("_bank" if r["keys"].get("reduction_core_banks") or pc.get("reduction_core_banks") else "")
for r in R:
    n = r["map"] = name(r); d = {} if r["driver"] == "exp1" else json.loads(Path(r["row"]).read_text())
    M.setdefault(n, dict(name=n, row=r["row"], bank=n.endswith("_bank"), foreign=r["axons"] == 128, axons=r["axons"], neurons=r["neurons"], cores=25 if n == "256x256_25cores" else {"256x256": 206, "128x64": 342}.get(n.split("_")[0], 242), requests=0, rows=[])); M[n]["requests"] += 1
    if r["row"] not in M[n]["rows"]: M[n]["rows"].append(r["row"])
(T / "out/maps.json").write_text(json.dumps(list(M.values()), indent=1)); (T / "out/requests.json").write_text(json.dumps(R, indent=0))
for m in M.values(): print(m["name"], m["requests"], [str(Path(x).parent.name) + "/" + Path(x).name for x in m["rows"]])
