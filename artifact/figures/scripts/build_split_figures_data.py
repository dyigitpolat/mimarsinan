import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD, NEW = HERE / "data_version_2", HERE / "data"
REWORK = Path("records/revision")
LOOP = Path("records/revision/fpga_demonstration/closed_loop/comparison.json")
SEARCH = Path("records/revision/fpga_demonstration/closed_loop/search/wide_mlp.json")
SILENT = Path("records/refinement/wrong_deployments/results.json")
RETIRED = ("fig_compare.json", "fig_area.json")


def old(name):
    return json.loads((OLD / f"{name}.json").read_text())


def record(path):
    path = Path(path)
    return json.loads(path.read_text()), {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write(name, doc):
    (NEW / f"{name}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def pick(doc, *keys):
    return {k: doc[k] for k in keys if k in doc}



def random_rules():
    d = old("fig_exact")
    single, s_src = record(REWORK / "random_tests/single/single_conditions.json")
    table, t_src = record(REWORK / "static_verification/detect/record/table.json")
    differ = sum(c["differ"] for c in single["conditions"].values())
    if not differ == single["differ"] == table["all"]["differ"] == sum(r["differ"] for r in d["controls"]["removed"]):
        raise SystemExit("the counts of differing deployments disagree")
    detection = {"differ": {"value": single["differ"], "source": dict(s_src, field="differ")},
                 "accuracy": {"value": single["decision_changed"], "source": dict(s_src, field="decision_changed")},
                 "verification": {"value": table["all"]["differ_flagged"], "source": dict(t_src, field="all/differ_flagged")}}
    write("fig_random_rules", {"figure": "fig_random_rules", "detection": detection, "controls": pick(d["controls"], "baseline", "removed", "source")})
    write("fig_agreement", {"figure": "fig_agreement", "families": d["families"]})


def exact():
    ""
    names = {r["id"]: r["label"] for r in old("fig_exact")["controls"]["removed"]}
    doc, src = record(SILENT)
    rows = [r for r in doc["rows"] if r["kind"] == "rule" and r["outcome"] == "wrong outputs"]
    marks = [{"rule": r["rule"], "label": names[r["rule"]], "data": r["data"], "network": r["network"], "seed": r["seed"],
              "accuracy_change_pp": r["accuracy_change_pp"], "accepted": r["passes_accuracy_test"]["0.5"],
              "verification_rejected": r["static_rejected"]} for r in rows]
    if len(marks) != 276 or sum(m["accepted"] for m in marks) != 217 or not all(m["verification_rejected"] for m in marks):
        raise SystemExit("the counts of wrong, accepted or rejected deployments disagree")
    write("fig_exact", {"figure": "fig_exact", "tolerance_pp": 0.5, "source": dict(src, field="rows of kind rule with wrong outputs"), "marks": marks})


def compilers():
    d = old("fig_compare")
    protocol = REWORK / "published_compilers" / "PROTOCOL.md"
    src = {"file": str(protocol), "sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
           "field": "Set C (inputs)"}
    side = {"MimarSinan": 224, "PIMCOMP-NN, element mode": 224, "PIMCOMP-NN, default mode": 224, "CIMFlow": 32}
    host = "caption of Fig. 8 in version 2 of the paper, no record of its own"
    tools = [dict(t, input_side=side[t["name"]], host_cpu=t["role"] == "ours", setup_source=src, host_cpu_source=host) for t in d["tools"]]
    note = "Swin V2 (three networks) runs at 256 instead of 224 in MimarSinan and PIMCOMP-NN"
    write("fig_compilers", {"figure": "fig_compilers", "tools": tools, "input_side_note": note})
    write("fig_corecounts", {"figure": "fig_corecounts", "budgets": d["budgets"]})


def estimates():
    c, a = old("fig_compare"), old("fig_area")
    loop, l_src = record(LOOP)
    search, s_src = record(SEARCH)
    runs = [{"label": r["label"], "design": r["design_name"], "predicted_ms": r["pred_device_ms"], "measured_ms": r["measured_device_ms"],
             "predicted_at": r["predicted_at"]} for r in loop["cards"] if r.get("predicted_at") and r.get("err_pred_device") is not None]
    if len(runs) != 85 or len(search["results"]) != 91:
        raise SystemExit("not 85 runs or not 91 designs")
    best = min(search["results"], key=lambda r: r["tpi_jetson_ms"])
    designs = [{"design": r["design"], "predicted_ms": r["device_ms"], "with_host_ms": r["tpi_jetson_ms"], "selected": r is best}
               for r in search["results"]]
    fpga = {"runs": runs, "runs_source": dict(l_src, field="cards with predicted_at and err_pred_device"),
            "designs": designs, "designs_source": dict(s_src, field="results"),
            "selected_run": "U16_mlp_k16_resident"}
    write("fig_estimates", {"figure": "fig_estimates", "references": c["references"], "parity": a["parity"], "parity_stats": a["stats"],
                            "parity_sources": a["sources"], "fpga": fpga})
    write("fig_area_parts", {"figure": "fig_area_parts", **pick(a, "stacks_all", "stacks_axis", "sources", "provenance")})
    write("fig_area_passes", {"figure": "fig_area_passes", **pick(a, "ladder", "dies", "ladder_readings", "sources", "provenance")})


def manifest():
    files = sorted(p for p in NEW.glob("*.json") if p.name not in RETIRED)
    (NEW / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))


if __name__ == "__main__":
    for step in (random_rules, exact, compilers, estimates, manifest):
        step()
    print("data files and MANIFEST.sha256 written")
