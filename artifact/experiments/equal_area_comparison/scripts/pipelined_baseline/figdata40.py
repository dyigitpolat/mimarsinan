""
import hashlib, json, sys
from pathlib import Path
R = Path("records/revision"); PB = R / "equal_area"; F = json.loads((PB / "out/FRONTS.json").read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]; T = json.loads((PB / "out/table6.json").read_text())["table6"]
OLD = json.loads((R / "paper_work/rework/figures/data/fig_samearea.json").read_text()); AXES = {"time": "time_us", "energy": "energy_uJ"}; main = F["fronts"]["main"]
def steps(side, ax): p = sorted((m[AXES[ax]], m["accuracy"], m["network"], m["inputs_per_run"]) for m in side["front"]); return {"x": [q[0] for q in p], "y": [q[1] for q in p], "network": [q[2] for q in p], "inputs_in_flight": [q[3] for q in p]}
def members(side, ax): p = [m for k in ("front", "off_the_front") for m in side[k]]; return {"x": [m[AXES[ax]] for m in p], "y": [m["accuracy"] for m in p], "network": [m["network"] for m in p], "inputs_in_flight": [m["inputs_per_run"] for m in p]}
panels = {ax: {"single": {b[1:]: steps(main[b]["one"][ax]["load_once"], ax) for b in ("K64", "K16", "K1")}, "single_members": {b[1:]: members(main[b]["one"][ax]["load_once"], ax) for b in ("K64", "K16", "K1")}, "multi": {b[1:]: steps(main[b]["one"][ax]["rewriting"], ax) for b in ("K64", "K16", "K1")}, "source": f"FRONTS.json {sha(PB / 'out/FRONTS.json')} fronts/main/K*/one/{ax}"} for ax in AXES}
f4 = lambda x: float(f"{x:.4g}"); mk = {K: {n: {"name": T[K][n]["network"], "acc": OLD["marks"][n]["acc"], "time": f4(T[K][n]["time_us"]), "energy": f4(T[K][n]["energy_uJ"]), "inputs_in_flight": T[K][n]["inputs_in_flight"]} for n in ("fill", "half", "x07", "x1")} for K in ("64", "16", "1")}
rt = {K: {n: {ax: T[K][n][AXES[ax]] / T[K]["fill"][AXES[ax]] for ax in AXES} for n in ("x07", "x1")} for K in mk}
o = {"figure": "fig_samearea", "split": OLD["split"], "reading": OLD["reading"], "chip": "242 cores, inter-pass buffer of 40,960 bytes, single-load networks at their fastest schedule at each batch", "panels": panels, "marks": mk["64"], "ratios": rt["64"], "marks_by_batch": mk, "ratios_by_batch": rt, "gains": OLD["gains"], "sources": {"fronts": [str(PB / "out/FRONTS.json"), sha(PB / "out/FRONTS.json")], "table6": [str(PB / "out/table6.json"), sha(PB / "out/table6.json")], "gains": OLD["sources"]["gains"]}}
Path(sys.argv[1]).write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(rt))
