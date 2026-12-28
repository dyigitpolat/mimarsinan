""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from t3 import *; from cell import driver, the_run
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); a = ap.parse_args(); tree_state(); common, harvest = driver(); import numpy as np
cell = cells()[a.key]; out = ROOT / "rows" / a.key; work = Path(json.loads((out / "session.json").read_text())["working_directory"])
def load(run):
    with open(run / "Soft Core Mapping.ir_graph.pickle", "rb") as h: return harvest._ProgramUnpickler(h).load()
new, old = load(work), load(the_run(cell)); p, q = new.get_neural_cores(), old.get_neural_cores(); dn, do = set(new.dynamic_bank_bindings or {}), set(old.dynamic_bank_bindings or {}); r = {"cores": [len(p), len(q)], "names_equal": [n.id for n in p] == [n.id for n in q], "compared": 0, "matrices_differ": 0, "weights": 0, "payload_cores": 0, "payload_role_differs": 0}
for x, y in zip(p, q):
    pay = x.weight_bank_id in dn; r["payload_role_differs"] += int(pay != (y.weight_bank_id in do))
    if pay: r["payload_cores"] += 1
    m, n = np.asarray(new.resolve_core_matrix(x)), np.asarray(old.resolve_core_matrix(y)); r["compared"] += 1; r["weights"] += int(m.size); r["matrices_differ"] += int(m.shape != n.shape or not np.array_equal(m, n, equal_nan=pay))
for name, g in (("new", new), ("record", old)):
    used = {c.weight_bank_id for c in g.get_neural_cores() if c.weight_bank_id is not None}; own = [c for c in g.get_neural_cores() if c.weight_bank_id is None]
    r[name] = {"banks": len(used), "cores_with_a_copy_of_their_own": len(own), "weights_stored": int(sum(np.prod(g.weight_banks[k].core_matrix.shape) for k in used) + sum(np.prod(c.core_matrix.shape) for c in own))}
write(out / "resolved.json", r); print(json.dumps(r))
