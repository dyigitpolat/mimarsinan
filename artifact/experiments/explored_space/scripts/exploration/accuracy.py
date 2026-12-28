""
import sys
from lib import *

CL5 = RA / "11_wave2" / "explore" / "cl5" / "scripts"


def parameters_of(platform, deployment=None):
    sys.path.insert(0, str(CL5)); import cl5_resolve; sys.path.pop(0)
    return cl5_resolve.computation_of(platform, deployment)


def row_platform(config):
    from mimarsinan.config_schema.runtime import run_config
    from mimarsinan.pipelining.core.platform_constraints_resolver import build_platform_constraints_resolved
    flat = run_config(copy.deepcopy(config["deployment_parameters"]), copy.deepcopy(config["platform_constraints"]))
    return build_platform_constraints_resolved(flat), flat


def verified(row: Path):
    ""
    try:
        r = json.loads((row / "result.json").read_text())
    except (OSError, ValueError):
        return None, "no result"
    k9, k45 = r.get("K9") or {}, r.get("K4_K5_pipeline") or {}
    gates = [((k45.get(k) or {}).get("verdict")) for k in ("K4_value_parity_gate", "K5_value_twin_certificate")]
    if r.get("status") != "complete" or k9.get("correct") is None:
        return None, f"status {r.get('status')}"
    if gates != ["PASS", "PASS"] or (r.get("static_program_check") or {}).get("theorem_1_failed") is not False:
        return None, f"not verified: gates {gates}"
    return {"correct": int(k9["correct"]), "images": int(k9["images"]), "checkpoint": (r.get("K0") or {}).get("sha256")}, ""


def inherit(folders):
    ""
    out = {}
    for key, name in TRAINED.items():
        case = Case(key, TRAINED_CHIP); mine = parameters_of(case.platform(1000, "shared"), None); _m, ckpt = trained_model(key)
        rows, others = [], []
        for folder in folders:
            for row in sorted(Path(folder).glob(f"{name}.*")):
                if not (row / "config.json").exists() or ".disc." in row.name:
                    continue
                config = json.loads((row / "config.json").read_text())
                if config["platform_constraints"].get("target") != TRAINED_CHIP:
                    continue
                platform, _flat = row_platform(config); theirs = parameters_of(platform, None)
                got, why = verified(row); differ = sorted(k for k in mine if mine[k] != theirs[k])
                rec = {"row": str(row), "cores": platform["cores"][0]["count"], "verified": got is not None, "why": why, **(got or {}), "differs_in": differ}
                (rows if not differ and got and got["checkpoint"] == ckpt["sha256"] else others).append(rec)
        counts = {(r["correct"], r["images"]) for r in rows}
        if len(counts) > 1:
            raise SystemExit(f"DEFECT: {name}: verified rows with equal computation parameters count differently: {counts}")
        out[key] = {"parameters": mine, "accuracy": dict(zip(("correct", "images"), counts.pop())) if counts else None, "rows": rows, "not_taken": others}
    return out


if __name__ == "__main__":
    r = inherit(sys.argv[1:] or [E2E / "routeb" / "rows_r20", "records/revision/half_weights/rows"])
    for k, v in r.items():
        print(k, v["accuracy"], "taken:", [(Path(x["row"]).name, x["correct"]) for x in v["rows"]], "| not taken:", [(Path(x["row"]).name, x["differs_in"] or x["why"]) for x in v["not_taken"]])
