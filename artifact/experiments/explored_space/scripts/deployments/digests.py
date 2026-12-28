""
import sys
from lib5 import *

key, out = sys.argv[1], sys.argv[2]; rec = Record(out, format="v5-digests/1", record="--smoke" not in sys.argv, network=key, state=code_state())
want = [c for c in json.loads((EXP1 / "out" / "exp1.json").read_text())["v5_configurations"] if c["network"] == key]
case = rec.step("network", lambda: (lambda c: (c.network, c)[1])(X.Case(key, X.TRAINED_CHIP))); rec["checkpoint"] = case.checkpoint
entries = None; rows = rec["configurations"] = []; census = {}
for c in sorted(want, key=lambda c: (c["cores"], c["order"])):
    n = c["cores"]
    if n not in census: census = {n: rec.step(f"layout {n}", lambda: case.census(n))}
    s = rec.step(f"plan {n} {c['order']}", lambda: case.plan(census[n], n, c["order"])); f = X.loaded(s)
    rows.append({"cores": n, "order": c["order"], "expected": c["plan"], "found": X.digest_of(s), "content": X.content_of(s), **f}); rows[-1]["equal"] = rows[-1]["expected"] == rows[-1]["found"]; print(rows[-1], flush=True)
from mimarsinan.mapping.lanes.model_lanes import lane_absorbed
from mimarsinan.torch_mapping.encoding_layers import segment_entry_perceptrons
from mimarsinan.mapping.support.quantizer_state import perceptron_fx_names
repr_ = case.network.mapper_repr; names = {id(p): n for n, p in perceptron_fx_names(repr_).items()}
flow = type("Flow", (), {"get_mapper_repr": lambda self: repr_})(); platform = case.platform(1000, "shared")
found = {names.get(id(p)) for p in segment_entry_perceptrons(repr_, lane_absorbed(flow, platform))}
state = json.loads(Path(case.document["platform_constraints"]["quantizer_state"]["file"]).read_text()); declared = {n for n, b in state["perceptrons"].items() if "entry" in b}
rec["segment_entries"] = {"by_this_tree": len(found), "declared_in_the_map": len(declared), "equal": found == declared, "only_tree": sorted(map(str, found - declared)), "only_map": sorted(declared - found)}
rec["all_equal"] = all(r["equal"] for r in rows); rec["ended"] = "complete"; rec.save(); print(key, "configurations", len(rows), "all digests equal", rec["all_equal"], rec["segment_entries"], rec["wall_s"], "s", rec["peak_gb"], "GB")
