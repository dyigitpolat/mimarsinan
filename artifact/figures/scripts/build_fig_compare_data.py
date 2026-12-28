""
import argparse
import json
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--counts", default=ROOT / "published_compilers/results.json", type=Path)
ap.add_argument("--old", default=ROOT / "published_compilers/fig_compare.corrected.json", type=Path)
ap.add_argument("--ours", type=Path)
ap.add_argument("--chips", type=Path)
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_compare.json", type=Path)
a = ap.parse_args()

C = json.loads(a.counts.read_text())["counts"]["C"]
old = json.loads(a.old.read_text())


def tool(name, role, c, source, open_=False):
    assert c["computes"] <= c["compiled"] <= c["accepted"] <= c["of"] == 80
    return {"name": name, "role": role, "computes": c["computes"], "undecided": c.get("undecided", 0), "omits": c["compiled"] - c["computes"] - c.get("undecided", 0),
            "no_program": c["accepted"] - c["compiled"], "not_accepted": c["of"] - c["accepted"], "source": source, "open": open_}


ours = json.loads(a.ours.read_text()) if a.ours else {"accepted": 78, "compiled": 66, "computes": 66, "of": 80}
tools = [tool("MimarSinan", "ours", ours, str(a.ours) if a.ours else "placeholder, not a reading (classifier_deployments)", a.ours is None)]
for key, name in (("pimcomp_element", "PIMCOMP-NN, element mode"), ("pimcomp_batch", "PIMCOMP-NN, default mode"), ("cimflow", "CIMFlow")):
    tools.append(tool(name, "prior", C[key], f"{a.counts.name}#counts/C/{key}"))

REC = "frozen_sources/w22_keys_t1_20261123T055229 .../record_644b4c3bc5d7/readings/split/nonblind.txt, section R6"
loads = {("PIMCOMP-NN", 3): 922, ("PIMCOMP-NN", 12): 228, ("CIMFlow", 9): 42, ("CIMFlow", 36): 21, ("CIMFlow", 64): 21}
budgets = []
for p in old["budgets"]["pairings"]:
    rows = [{"cores": b["cores"], "passes": b["toolchain_passes"], "loads": loads[p["tool"], b["cores"]],
             "other": b["compiler"].get("stages")} for b in p["below_need"]]
    budgets.append({"tool": p["tool"], "need": p["need_cores"]["value"], "rows": rows, "source": REC})

chips = json.loads(a.chips.read_text()) if a.chips else {}
CV7 = "wide_layers/cv7/*.json (cv7_table.py)"
rows = [
    {"id": "fpga_law", "label": "FPGA runs, pass-time formula", "group": "Measured", "time": [0.99955, 1.00045], "source": "numbers: loopdeviceerr"},
    {"id": "fpga_lin", "label": "ODIN core on FPGA, linear model", "group": "Measured", "time": [0.954, 1.062], "source": "numbers: cardstreamerr, cardresidenterr"},
    {"id": "fpga_lin_wide", "label": "Widened core on FPGA, linear model", "group": "Measured", "time": [0.922, 3.98], "source": "numbers: cardstreamerrwide, cardresidenterrwide"},
    {"id": "loihi", "label": "Loihi, MNIST network", "group": "Measured", "time": 0.28, "energy": 1.39, "source": "published values of Loihi"},
    {"id": "jia21_cnn", "label": "16 nm in-memory chip, CNN", "group": "Measured", "time": 1.42, "energy": 1.57, "source": CV7},
    {"id": "jia21_r50", "label": "16 nm in-memory chip, ResNet-50", "group": "Measured", "time": 1.29, "energy": 0.43, "source": CV7},
    {"id": "jia20_4b", "label": "65 nm in-memory chip, 4-bit CNN", "group": "Measured", "time": 1.91, "energy": 0.86, "source": CV7},
    {"id": "jia20_1b", "label": "65 nm in-memory chip, 1-bit CNN", "group": "Measured", "time": 2.10, "energy": 2.58, "source": CV7},
    {"id": "cimflow", "label": "CIMFlow simulator, on-chip weights", "group": "Simulated", "time": [1.3, 1.9], "energy": [1.3, 1.9],
     "source": "numbers: simlatencyall, simmdenergyall"},
    {"id": "sanafe", "label": "SANA-FE simulator", "group": "Simulated", "energy": 1.0244, "source": "numbers: sanafeenergy"}]
for r in rows:
    if r["id"] in chips:
        r.update(chips[r["id"]], source=str(a.chips))
a.out.write_text(json.dumps({"name": "fig_compare", "tools": tools, "budgets": budgets, "references": rows}, indent=1) + "\n")
print("wrote", a.out)
