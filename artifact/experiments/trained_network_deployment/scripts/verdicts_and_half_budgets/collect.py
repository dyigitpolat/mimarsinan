""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from t3 import *
import inet
RUN = RECORD; OVER = {"xwhalf": {}}
WEIGHTS = {"C1": 11215332, "C2": 5612700, "C3": 2818340, "C4": 1442692, "C5": 711876, "R10w100": 4946532, "R10w050": 1250660, "S1": 779206, "S4": 3851496, "ViT": 3720804}
LIF_ON_CORES = {"C1": 4718592, "C5": 294912}
def overflow(key, cores):
    m, t = key.split(".")[:2]; geo = key.rsplit(".", 1)[1]; x, y = map(int, geo.split("x")); return round((LIF_ON_CORES[m] if t == "T-LIF" else WEIGHTS[m]) / (cores * x * y), 6)
out = []
def entry(key, network, column, primary, cores_printed=None, over=None):
    f = RUN / "rows" / key / "t3.json"; e = {"row": network, "column": column, "key": key, "cell": primary}
    if not f.exists():
        jobs = {p.stem.rsplit(".", 1)[1]: p.read_text().strip() for p in (RUN / "jobs").glob(f"{key}.*.rc")}; e.update(status="no result", jobs=jobs); out.append(e); return
    r = json.loads(f.read_text()); p, o, own = r["plan"], r["outputs"], r.get("outputs_of_the_pipelines_own_read") or {}; cores = p["cores_declared"]["new"]
    clean = r["record"] and r["tree"]["frozen"] and r["verified_for_every_input"] and r["plan_equal"] and o["outputs_differ"] == 0 and own.get("classes_differ", 0) == 0 and ("note" in own or own.get("outputs_differ", 0) == 0) and (r.get("network_equal") is not False)
    e.update(status="clean" if clean else "exception", cores=cores, weight_overflow=over if over is not None else overflow(key, cores), passes=p["pass_count"]["new"] or 1, passes_in_the_record=p["pass_count"]["record"] or 1, writing_passes=p["reprogram_passes"]["new"], writing_passes_in_the_record=p["reprogram_passes"]["record"],
             plan_equal=r["plan_equal"], plan_differs_at={k: v for k, v in p.items() if not v["equal"]}, verdict=r["static_check"]["theorem1"]["verdict"], verdict_passed=r["static_check"]["theorem1"]["passed"], verdict_open=r["static_check"]["theorem1"]["open"], proposition2=r["static_check"]["proposition2"]["verdict"],
             host_operations=(r["host_condition"][0] if isinstance(r["host_condition"], list) else r["host_condition"]).get("program_host_ops"), compared={"images": o["images"], "outputs": o["outputs"], "executor": o["executor"], "pipeline_read": {k: own.get(k) for k in ("distinct_images", "outputs", "outputs_differ", "classes_differ", "correct", "correct_in_the_record", "note") if k in own},
             "network_state_equal": r.get("network_equal"), "untiled_ir_tiled_ir_program_equal": r.get("equal"), "equal_apart_from_the_declared_host_key": {k: v["equal"] for k, v in (r.get("equal_apart_from_the_declared_key") or {}).items()} or None, "ir_fields_that_differ": {n: sorted(d.get("fields", {})) or d.get("top_level_fields") for n, d in (r.get("differences") or {}).items()}},
             outputs_differ=o["outputs_differ"], document_changes=sorted(r.get("changes_to_the_document") or {}), row_of_record=r["row_of_record"], program_digest=(r.get("digests", {}).get("program") or {}).get("new"), program_file_sha256=r["program_file_sha256"], path=r["folder"])
    if (RUN / "rows" / key / "resolved.json").exists() and list(e["plan_differs_at"]) == ["params_reloaded"]:
        v = json.loads((RUN / "rows" / key / "resolved.json").read_text()); e["status"] = "exception: loaded weight count only" if v["names_equal"] and not v["matrices_differ"] and not v["payload_role_differs"] and o["outputs_differ"] == 0 and r["verified_for_every_input"] else e["status"]
        e["cause"] = (f"Commit 9ec5fc72 (mapping/layout/ir_mapping/fc.py, mappers/position_cores.py): a linear layer over several positions whose fan-in exceeds a core now shares one weight bank per output tile. "
                      f"The October program stored {v['record']['weights_stored']:,} weights, {v['record']['cores_with_a_copy_of_their_own'] - v['new']['cores_with_a_copy_of_their_own']} cores with a copy of their own; the new one stores {v['new']['weights_stored']:,}. "
                      f"The weight matrix of every one of the {v['compared']:,} soft cores is equal, and so are the untiled IR, passes, cores and outputs.")
    if key == "vit_b_16.neurram.W.chip" and list(e["plan_differs_at"]) == ["params_reloaded"] and e["outputs_differ"] == 0 and r["verified_for_every_input"]:
        mlp, rest = 12 * (768 * 3072 * 2 + 3072 + 768), 768 * 768 + 768 + 768 * 1000 + 1000; v = e["plan_differs_at"]["params_reloaded"]
        if v["new"] == mlp + rest and v["record"] == 197 * mlp + rest:
            e["status"] = "exception: loaded weight count only"
            e["cause"] = ("Commit 9ec5fc72, as in the ViT-Lite rows. The two counts are exact: the record stored 197 copies (one per token) of the 24 linear layers in the encoder blocks and one copy of the patch embedding and the classifier; the new program stores "
                          "each weight and bias once. The record keeps no IR, so the cores were not compared one by one. Passes, cores and outputs are equal.")
    out.append(e)
main_of = {"Chip": ".B5."}
for k, c in cells().items(): entry(k, c["network"], c["column"], c["column"] in ("M", "Half") or main_of["Chip"] in k)
G = I = inet.RECORDS
for k, (n, c) in inet.ROWS.items():
    if "+pm" in k and "x4" not in k and not (RUN / "rows" / k / "t3.json").exists(): continue
    g = json.loads((G / f"{k.split('.')[0]}.neurram.W.group.json").read_text())["x"]["shape_only"]["x_fluid"] / (c / 48); entry(k, n, f"ImageNet, {c} NeuRRAM cores", True, c, round(g, 6))
write(T3 / "out" / "t3.json", {"tree": {"path": str(WT), "commit": COMMIT, "tag": TAG}, "protocol_sha256": sha(T3 / "PROTOCOL.md"), "cells": out})
for e in out: print(e["row"][:42].ljust(42), e["column"][:12].ljust(12), e["key"].split(".")[-2 if "neurram" not in e["key"] else -1].ljust(9), e["status"].ljust(10), *(str(e.get(k)) for k in ("cores", "weight_overflow", "passes", "writing_passes", "plan_equal", "outputs_differ")), str(e.get("verdict"))[:26])
