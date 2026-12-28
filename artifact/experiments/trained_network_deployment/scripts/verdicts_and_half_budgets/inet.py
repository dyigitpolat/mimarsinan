""
from __future__ import annotations
import argparse, contextlib, json, os, resource, sys, time, traceback
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from t3 import *
I = A12 / "imagenet"; RECORDS = I / "records" / "63d7c3274503"; START = "Soft Core Mapping"
ROWS = {"resnet50.neurram.W.chipx4+pm": ("ResNet-50", 192), "resnet18.neurram.W.chipx4+pm": ("ResNet-18", 192), "mobilenet_v2.neurram.W.chip": ("MobileNetV2", 48), "densenet121.neurram.W.chip": ("DenseNet-121", 48), "vit_b_16.neurram.W.chip": ("ViT-B/16", 48),
        "mobilenet_v2.neurram.W.chip+pm": ("MobileNetV2, one copy of each kernel", 48), "densenet121.neurram.W.chip+pm": ("DenseNet-121, one copy of each kernel", 48)}


def driver():
    sys.path.insert(0, str(I / "driver"))
    import torch
    torch.set_num_threads(1)
    import w38common as c, provider, members_builder
    c.install_data_guard(); return c


def document(key):
    rec = RECORDS / key; ses = json.loads((rec / "session.json").read_text())
    if ses["status"] != "ran" or sha(rec / "config.json") != ses["config_sha256"]: raise SystemExit(f"REFUSED: {rec}/config.json is not the document of the row's session")
    doc = json.loads((rec / "config.json").read_text()); work = ROOT / "runs" / key; view = work / "view"; view.mkdir(parents=True, exist_ok=True); ch = {}
    v = ses["view"]
    if v["split"] != "subset" or v["test_images"] != 256: raise SystemExit(f"REFUSED: the record's view is {v}")
    write(view / "view.json", v)
    for sec, k, x in ((doc["deployment_parameters"], "weight_source", str(work / "weights_canonical_state.pt")), (doc, "datasets_path", str(view)), (doc, "generated_files_path", str(work)), (doc["deployment_parameters"], "host_kernel_evaluation", "per_sample")): ch[k] = [sec.get(k), x]; sec[k] = x
    return doc, ch, ses, work


def step(a, name, go):
    state = tree_state(); c = driver(); out = ROOT / "rows" / a.key; out.mkdir(parents=True, exist_ok=True); doc, ch, ses, work = document(a.key); rec = {"key": a.key, "part": name, "record": ROOT == RECORD, "tree": state, "scripts": scripts(), "changes": ch, "row_of_record": str(RECORDS / a.key), "started": time.strftime("%F %T %z")}
    if name == "prefix":
        import run_row
        k0, path = run_row.k0_weights(a.key.split(".")[0], work); rec["weights"] = k0; write(out / "config.json", doc); write(out / "changes.json", ch)
        if k0["canonical_state_digest"] != ses["K0"]["canonical_state_digest"]: raise SystemExit("REFUSED: the weights are not the record's")
    elif json.loads((out / "config.json").read_text()) != doc: raise SystemExit("REFUSED: the document changed between the two parts")
    from mimarsinan.pipelining.session import PipelineSession
    census = Census(); census.install(); t, log = time.time(), open(out / f"pipeline_{name}.log", "w", buffering=1)
    try:
        with contextlib.redirect_stdout(log):
            s = PipelineSession.from_config(json.loads(json.dumps(doc))); rec["working_directory"] = s.parsed.working_directory
            try: go(s)
            finally: s.finish()
        rec["status"] = "ran"
    except BaseException as e: rec.update(status="refused_or_failed", error=f"{type(e).__name__}: {e}"[:4000], traceback=traceback.format_exc()[-6000:])
    finally: log.close()
    rec["census"] = census.save(out) if census.y else None
    rec.update(wall_s=round(time.time() - t, 1), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); write(out / f"session_{name}.json", rec)
    print(json.dumps({k: rec.get(k) for k in ("key", "part", "status", "error", "wall_s", "peak_gb", "census")}, indent=1), flush=True); return 0 if rec["status"] == "ran" else 1


def prefix(a):
    def go(s): s.surface_config_advisories(); s.pipeline.run(stop_step="Normalization Fusion")
    return step(a, "prefix", go)


def mapped(a):
    def go(s):
        p = s.pipeline; p.load_cache()
        if p.get_resolved_start_step(START) != START: raise SystemExit("REFUSED: the first part does not feed a start at Soft Core Mapping")
        p.run_from(START, stop_step=a.stop_after) if a.stop_after else p.run_from(START)
    return step(a, "map", go)


def compare(a):
    import numpy as np, torch
    from cell import verdict
    state = tree_state(); c = driver(); out = ROOT / "rows" / a.key; ref = RECORDS / a.key; name, cores = ROWS[a.key]; ses = json.loads((out / "session_map.json").read_text()); work = Path(ses["working_directory"])
    res = {"key": a.key, "network": name, "column": "NeuRRAM cores", "record": ses["record"], "row_of_record": str(ref), "tree": state, "changes_to_the_document": ses["changes"], "scripts": ses["scripts"]}
    rec, full, st = verdict(work); res["static_check"] = st; res["verified_for_every_input"] = bool(st["theorem1"]["passed"] and str(st["theorem1"]["verdict"]).startswith("verified for every input against the IR at unbounded geometry"))
    old = json.loads((ref / "result.json").read_text()); s = rec["schedule"]; res["plan"] = {}
    sys.path.insert(0, str(DRIVER)); import importlib.util
    spec = importlib.util.spec_from_file_location("e2e_harvest_census", I / "driver" / "harvest.py"); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    import pickle
    with open(work / "hybrid_mapping.pickle", "rb") as f: m = pickle.load(f)
    cen = h.mapping_census(m) if hasattr(h, "mapping_census") else {}; od = old["deployment"]
    for k in sorted(set(cen) & set(od)): res["plan"][k] = {"new": cen[k], "record": od[k], "equal": cen[k] == od[k]}
    orec = old.get("record") or {}; os_ = orec.get("schedule") or orec
    for k in ("pass_count", "reprogram_passes", "params_reloaded"): res["plan"][k] = {"new": s.get(k), "record": os_.get(k), "equal": s.get(k) == os_.get(k)}
    dc = json.loads((work / "Model Configuration.platform_constraints_resolved.json").read_text())["cores"]; n = sum(q["count"] for q in dc); res["plan"]["cores_declared"] = {"new": n, "record": cores, "equal": n == cores}; res["plan_equal"] = all(v["equal"] for v in res["plan"].values())
    member = c.members()[a.key.split(".")[0]]; tf = c.composed_transform(member); ids = {}
    for i, e in enumerate(c.split_entries("subset", 256)): ids[hashlib.sha256(tf(c.load_image(e)).numpy().astype("float32").tobytes()).hexdigest()] = i
    v = np.load(out / "census_outputs.npy"); at = np.array([ids[q] for q in np.load(out / "census_input_sha.npy")]); w = np.load(ref / "packed_prefix_fp64.npy")[at]
    res["outputs"] = {"executor": "the pipeline's own read of the deployed program in float64, the row's first 256 subset images", "distinct_images": int(len(set(at.tolist()))), **differ(v, w)}
    hc = [json.loads(q["detail"]) | {"passed": q["passed"]} for q in rec["accuracy"]["certificates"] if q["backend"] == "host"]; res["host_condition"] = [{k: q.get(k) for k in ("program_host_ops", "verdict", "passed")} for q in hc]
    res.update(static_check_seconds=round(full["wall_s"], 1), program_file=str(work / "hybrid_mapping.pickle"), program_file_sha256=sha(work / "hybrid_mapping.pickle"), session_s=ses["wall_s"], session_peak_gb=ses["peak_gb"], folder=str(out))
    write(out / "t3.json", res); print(json.dumps(res, indent=1, default=str)[:9000]); return 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("prefix", prefix), ("map", mapped), ("compare", compare)):
        s = sub.add_parser(n); s.add_argument("--key", required=True, choices=sorted(ROWS)); s.set_defaults(f=f)
        if n == "map": s.add_argument("--stop-after", default=None)
    a = ap.parse_args(); return a.f(a)


if __name__ == "__main__": sys.exit(main())
