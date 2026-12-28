""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("records/revision")
ap = argparse.ArgumentParser()
ap.add_argument("--exp1", default=ROOT / "exploration/out/exp1.json", type=Path)
ap.add_argument("--built", type=Path)
ap.add_argument("--out", default=ROOT / "paper_work/rework/figures/data/fig_space.json", type=Path)
a = ap.parse_args()
source = lambda p: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
E = json.loads(a.exp1.read_text())
if E["format"] != "exp1-collected/1" or E["errors"] or len(E["states"]) != 1:
    raise SystemExit(f"{a.exp1}: format {E['format']}, {len(E['errors'])} errors, {len(E['states'])} code states")
T = E["text"]

chips = []
for c in E["chips"]:
    pending = T["networks"] - c["samples"] - c["samples_without_design"] - c["builder_refusals"]
    if c["over_budget"] or c["samples"] != c["samples_equal"] or c["builder_refusals"] or pending < 0:
        raise SystemExit(f"{c['label']}: a timed-out candidate, a sample unlike its estimate or a builder refusal, which the figure does not draw")
    chips.append({"id": c["id"], "label": c["label"], "estimated": c["estimated"], "rejected": c["refused"], "samples_equal": c["samples_equal"],
                  "without_design": c["samples_without_design"], "samples_pending": pending})
total = lambda k: sum(c[k] for c in chips)
assert (total("estimated"), total("rejected")) == (T["candidates_estimated"], T["candidates_refused"])
assert (total("samples_equal"), total("without_design")) == (T["samples_equal"], T["samples_without_design"])

verified = set()
if a.built:
    rows = json.loads(a.built.read_text())
    for r in rows if isinstance(rows, list) else rows["rows"]:
        if r["status"] == "complete" and r["outputs_differ"] == 0:
            verified |= {(d["network"], d["cores"], d["order"]) for d in E["v5_configurations"]
                         if r.get("plan") == d["plan"] or (r.get("network"), r.get("cores"), r.get("order")) == (d["network"], d["cores"], d["order"])}
networks = []
for n in E["networks"]:
    seen = {(p["time_s"], p["energy_mj"]) for p in n["checked"]}
    built = [(n["key"], c, o) in verified or (t, e) in seen for c, o, t, e in zip(n["cores"], n["order"], n["time_s"], n["energy_mj"])]
    s = n["span"]
    networks.append({"id": n["id"], "label": n["label"], "chip": n["chip_label"], "accuracy": n["accuracy"] and {k: n["accuracy"][k] for k in ("count", "images", "pct")},
                     "candidates": n["configurations"], "plans": n["plans"], "span": {k: s[k] for k in ("time_factor", "energy_factor", "floor_margin_factor", "lifetime_h", "no_cell_written")},
                     **{k: n[k] for k in ("time_s", "energy_mj", "lifetime_h", "smaller_chip", "batch", "store", "cores", "order")}, "built": built})

bounds = []
for key in ("neurram", "isaac_like", "hermes_64"):
    rows = []
    for r in E["batch_bounds"]["configurations"][key]:
        life, rate = r["least_batch_life"], r["least_batch_rate"]
        if life is None or rate is None:
            raise SystemExit(f"{key}: a rewriting configuration without a reading")

        up = None if rate == "none" else math.ceil(rate)
        assert up is None or (rate > life) == (up > math.ceil(life))
        rows.append({"network": r["network"], "cores": r["cores"], "order": r["order"], "life": math.ceil(life), "rate": up})
    n = {"none": sum(r["rate"] is None for r in rows), "rate": sum(r["rate"] is not None and r["rate"] > r["life"] for r in rows)}
    n["life"] = len(rows) - n["none"] - n["rate"]
    was = E["batch_bounds"]["stricter"][key]
    assert (n["none"], n["rate"], n["life"]) == tuple(was.get(k, 0) for k in ("no batch meets the rate", "rate", "service life"))
    assert len(rows) == E["table_feasible"][key]["by_batch"]["64"]["rewriting"]
    bounds.append({"id": key, "label": E["table_feasible"][key]["label"], "configurations": rows, "stricter": n})

out = {"name": "fig_space", "sources": {"exp1": source(a.exp1), **({"built": source(a.built)} if a.built else {})}, "code": E["states"][0][0],
       "chips": chips, "totals": {"candidates": E["chips_total"]["points"], **{k: total(k) for k in ("estimated", "rejected", "samples_equal", "without_design", "samples_pending")}, "pairs": T["pairs"], "networks": T["networks"]},
       "networks": networks, "floor": E["floor"], "rate_per_s": E["rate_per_s"], "bounds": bounds}
a.out.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", a.out, out["totals"])
for n in networks:
    print(n["label"], n["candidates"], "candidates", "accuracy", n["accuracy"] and n["accuracy"]["pct"], "built", sum(n["built"]), {k: v["display"] for k, v in n["span"].items() if isinstance(v, dict)})
for b in bounds:
    print(b["label"], len(b["configurations"]), "rewriting, stricter bound", b["stricter"])
