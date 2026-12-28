""
import json, os, sys, time
from pathlib import Path
import numpy as np
W = Path("records/revision/multiplier_width"); K = "S4.T-INT.b.B0.256x256"; sys.path.insert(0, str(W / "scripts")); import pyr_row; pyr_row.setup(K)
import torch, common, harvest, inventory; torch.set_num_threads(1); t = time.time()
ses = harvest._session(K); cfg = harvest._config(K); x, _ = harvest.e01_inputs(inventory.member("S4"), cfg["data_provider_name"]); d = W / "rows" / K / "batch8"; d.mkdir(exist_ok=True)
flow, dtype, _, ar = harvest.executor(harvest._row(K), cfg, harvest.load_mapping(ses), d / "shim")
with torch.no_grad(): out = torch.cat([flow(x[i: i + 8].to(dtype)).double() for i in range(0, 40, 8)]).numpy()
a = np.load(W / "rows" / K / "parts" / "packed_fp64_00000_00040.npy"); r = {"images": 40, "outputs": int(a.size), "differ": int((a != out).sum()), "arithmetic": ar.line(), "s": round(time.time() - t)}
(d / "batch8.json").write_text(json.dumps(r, indent=1)); print(r); sys.exit(0 if r["differ"] == 0 else 1)
