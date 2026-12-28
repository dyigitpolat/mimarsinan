""
import sys, json, pickle
from pathlib import Path
sys.path.insert(0, "records/e2e/driver")
import numpy as np, common, e01_provider, e2e_members
W = Path("records/revision/half_weights"); out = {}
for d in sorted((W / "runs").glob("*/*_deployment_run")):
    f = d / "Soft Core Mapping.ir_graph.pickle"
    if not f.exists(): continue
    g = pickle.load(open(f, "rb")); dyn = set(g.dynamic_bank_bindings or {}); used = {getattr(n, "weight_bank_id", None) for n in g.get_neural_cores()} - {None}
    own = [n for n in g.get_neural_cores() if getattr(n, "weight_bank_id", None) is None]
    out[d.parent.name] = {"banks": len(used - dyn), "bank_cells": int(sum(np.prod(b.core_matrix.shape) for k, b in g.weight_banks.items() if k in used and k not in dyn)), "own_cores": len(own), "own_cells": int(sum(np.prod(n.core_matrix.shape) for n in own if n.core_matrix is not None))}
    print(d.parent.name, out[d.parent.name], flush=True)
(W / "plan" / "weights_on_chip.json").write_text(json.dumps(out, indent=1))
