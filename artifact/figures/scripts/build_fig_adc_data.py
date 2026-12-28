""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--submitted", default=ROOT / "paper_work/rework/figures/data/fig_chipprops.json", type=Path)
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_adc.json", type=Path)
a = ap.parse_args()
C = json.loads(a.submitted.read_text())["converter"]
series = [{k: s[k] for k in ("id", "label", "network", "dataset", "images", "points", "key", "source")} for s in C["series"]]
for s in series:
    s["points"] = sorted(s["points"], key=lambda p: -p["bits"])
out = {"name": "fig_adc", "sources": {"submitted": {"path": str(a.submitted), "sha256": hashlib.sha256(a.submitted.read_bytes()).hexdigest(), "part": "converter"}},
       "bits": C["bits"], "series": series, "ledger": {s["key"]: C["ledger"][s["key"]] for s in series},
       "gaps": [g for g in C["gaps"] if g["key"] == "adclosscifar"]}
a.out.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", a.out)
for s in series:
    print(s["label"], s["images"], [(p["bits"], round(p["loss_pp"], 2)) for p in s["points"]])
