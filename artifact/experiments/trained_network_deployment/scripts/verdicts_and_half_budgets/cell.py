""
from __future__ import annotations
import argparse, contextlib, json, os, pickle, resource, shutil, sys, time, traceback
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from t3 import *
FIRST, START = ("Model Configuration", "Model Building"), "Soft Core Mapping"


def driver():
    sys.path.insert(0, str(DRIVER))
    import torch
    torch.set_num_threads(1)
    import common, e01_provider, e2e_members, harvest
    return common, harvest


def the_run(cell): return next(Path(cell["run"]).glob("*_deployment_run"))


def document(key, cell):
    rec = cell["record"]; ses = json.loads((rec / "session.json").read_text())
    if sha(rec / "config.json") != ses["config_sha256"]: raise SystemExit(f"REFUSED: {rec}/config.json is not the document of the row's session")
    doc = json.loads((rec / "config.json").read_text()); dp, pc = doc["deployment_parameters"], doc["platform_constraints"]; ch = {}
    def put(sec, k, v):
        ch[k] = [sec.get(k), v]; sec[k] = v
    w = Path(cell["run"]) / "weights_module_state.pt"; want = ses["weight_source"]["sha256"]
    if sha(w) != want: raise SystemExit(f"REFUSED: {w} is not the row's weight file")
    put(dp, "weight_source", str(w)); put(doc, "generated_files_path", str(ROOT / "runs" / key))
    import common
    if not Path(doc["datasets_path"]).is_dir(): put(doc, "datasets_path", str(common.DATASETS_PATH))
    q = pc.get("quantizer_state")
    if q and sha(q["file"]) != q["sha256"]: raise SystemExit(f"REFUSED: {q['file']} changed")
    ops = (json.loads((rec / "result.json").read_text()).get("host_condition") or {}).get("program_host_ops")
    if ops and dp.get("host_kernel_evaluation") != "per_sample": put(dp, "host_kernel_evaluation", "per_sample")
    if ".T-LIF." in key and cell["column"] == "M": put(dp, "deployment_metric_full_eval", False); put(dp, "spike_count_parity_samples", 128)
    return doc, ch


def one_network(cache):
    ""
    import torch
    a, b = cache["Normalization Fusion.fused_model"], cache["Normalization Fusion.model"]; x, y = a[0].state_dict(), b[0].state_dict()
    if list(x) != list(y) or not all(torch.equal(x[k], y[k]) for k in x): raise SystemExit("REFUSED: the two stored networks after fusion differ")
    cache["Normalization Fusion.model"] = (a[0], *b[1:]); return True


def from_recorded(session, cell, out):
    ""
    import harvest, run_row
    from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache
    from mimarsinan.pipelining.core.engine import pipeline_resume
    src, pipe = the_run(cell), session.pipeline; session.surface_config_advisories(); pipe.run(stop_step=FIRST[-1])
    work = Path(pipe.working_directory); names = [n for n, _ in pipe.steps]; before = names[len(FIRST): names.index(START)]
    meta, mine, copied = json.loads((src / "metadata.json").read_text()), json.loads((work / "metadata.json").read_text()), {}
    need = run_row.split_need(pipe, START, pipeline_resume)
    for e, (strategy, name) in meta.items():
        if e.split(".", 1)[0] in before or e.startswith("__"):
            p = Path(PipelineCache.LOAD_STORE_STRATEGIES[strategy](name).path(str(src)))
            if not p.is_file(): copied[e] = "absent in the recorded run"; continue
            if e in need or e.startswith("__"): shutil.copy2(p, work / p.name); mine[e] = [strategy, name]; copied[e] = sha(p)
    for extra in ("ft_pass_walls.json", "retention_ledger.json"):
        if (src / extra).is_file(): shutil.copy2(src / extra, work / extra)
    (work / "metadata.json").write_text(json.dumps(mine)); pipe.load_cache()
    one = one_network(pipe.cache.cache)
    a, b = json.loads((src / "Model Configuration.platform_constraints_resolved.json").read_text()), json.loads((work / "Model Configuration.platform_constraints_resolved.json").read_text())
    write(out / "start.json", {"source_run": str(src), "one_network_under_both_names": one, "needed": need, "copied_by_sha256": copied, "recorded_network": harvest.tuned_network(src), "network": harvest.tuned_network(work),
                               "resolved_platform_differs_at": {k: [a.get(k, "absent"), b.get(k, "absent")] for k in sorted(set(a) | set(b)) if a.get(k, "absent") != b.get(k, "absent")}})
    if pipe.get_resolved_start_step(START) != START: raise SystemExit("REFUSED: the recorded entries do not feed a start at Soft Core Mapping")
    pipe.run_from(START)


def memo_for_window_programs():
    import lif_memo
    import mimarsinan.pipelining.pipeline_steps.mapping.hard_core_mapping_step as HS
    lif_memo.install(); check = HS.run_static_program_check
    def unpatched(*a, **k):
        with lif_memo.paused(): return check(*a, **k)
    HS.run_static_program_check = unpatched


def session(a):
    state = tree_state(); cell = cells()[a.key]; out = ROOT / "rows" / a.key; out.mkdir(parents=True, exist_ok=True); common, _ = driver()
    if cell["kind"] == "new": raise SystemExit("REFUSED: part A runs through lif_row.py")
    doc, ch = document(a.key, cell); write(out / "config.json", doc)
    rec = {"key": a.key, "record": ROOT == RECORD, "tree": state, "scripts": scripts(), "changes": ch, "row_of_record": str(cell["record"]), "started": time.strftime("%F %T %z")}; write(out / "changes.json", ch)
    from mimarsinan.pipelining.session import PipelineSession
    census = Census(); census.install()
    if ".T-LIF." in a.key and cell["column"] != "M": memo_for_window_programs(); rec["input_train_kept_between_passes"] = True
    t, log = time.time(), open(out / "pipeline_stdout.log", "w", buffering=1)
    try:
        with contextlib.redirect_stdout(log):
            s = PipelineSession.from_config(json.loads(json.dumps(doc)), sealed_paths=common.SEALED_PATHS); rec["working_directory"] = s.parsed.working_directory
            try: from_recorded(s, cell, out)
            finally: s.finish()
        rec["status"] = "ran"
    except BaseException as e: rec.update(status="refused_or_failed", error=f"{type(e).__name__}: {e}"[:4000], traceback=traceback.format_exc()[-6000:])
    finally: log.close()
    rec["census"] = census.save(out) if census.y else None
    rec.update(wall_s=round(time.time() - t, 1), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); write(out / "session.json", rec)
    print(json.dumps({k: rec.get(k) for k in ("key", "status", "error", "wall_s", "peak_gb", "census")}, indent=1), flush=True); return 0 if rec["status"] == "ran" else 1


def outputs(a):
    from types import SimpleNamespace
    tree_state(); common, harvest = driver(); import inventory, numpy as np, torch
    out = ROOT / "rows" / a.key; ses = json.loads((out / "session.json").read_text()); parts = out / "parts"; parts.mkdir(exist_ok=True)
    if ".T-LIF." in a.key and cells()[a.key]["column"] != "M": import lif_memo; lif_memo.install()
    x, _ = harvest.e01_inputs(inventory.member(a.key.split(".")[0])); m = harvest.load_mapping(ses); doc = json.loads((out / "config.json").read_text())
    flow, dtype, kind, arithmetic = harvest.executor(SimpleNamespace(target=a.key.split(".")[1]), doc, m, parts / f"shim_{a.lo:05d}"); t = time.time()
    with torch.no_grad(): y = torch.cat([flow(x[i: min(i + 8, a.hi)].to(dtype)).double() for i in range(a.lo, a.hi, 8)]).numpy()
    np.save(parts / f"outputs_{a.lo:05d}_{a.hi:05d}.npy", y); print(json.dumps({"key": a.key, "lo": a.lo, "hi": a.hi, "executor": kind, "s": round(time.time() - t, 1), "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}), flush=True); return 0


def node_differences(a, b, ID, drop):
    ""
    import dataclasses
    def fields(o): return {k: v for k, v in vars(o).items() if k not in drop and v is not None}
    def dig(v): return ID.Canon(drop)(v)
    out = {"nodes": [len(a.nodes), len(b.nodes)], "banks": [len(a.weight_banks), len(b.weight_banks)], "fields": {}, "node_ids_equal": [n.id for n in a.nodes] == [n.id for n in b.nodes]}
    def pair(what, p, q):
        fp, fq = fields(p), fields(q)
        for k in sorted(set(fp) | set(fq)):
            if (k in fp) != (k in fq): kind = "only in the record" if k in fp else "only in the new one"
            elif dig(fp[k]) != dig(fq[k]): kind = "differs"
            else: continue
            e = out["fields"].setdefault(f"{what}.{k}", {}).setdefault(kind, {"count": 0, "example": None}); e["count"] += 1
            if e["example"] is None: e["example"] = [str(fp.get(k))[:160], str(fq.get(k))[:160]]
    for p, q in zip(a.nodes, b.nodes): pair(type(p).__name__, p, q)
    for k in sorted(set(a.weight_banks) & set(b.weight_banks)): pair("WeightBank", a.weight_banks[k], b.weight_banks[k])
    out["bank_ids_equal"] = sorted(a.weight_banks) == sorted(b.weight_banks); out["output_sources_equal"] = dig(a.output_sources) == dig(b.output_sources)
    return out


def verdict(work):
    ""
    rec = json.loads((work / "deployment_record.json").read_text()); full = json.loads((work / "static_program_check.json").read_text()); st = {}
    for q in rec["accuracy"]["certificates"]:
        if q["backend"] == "static": d = json.loads(q["detail"]); st[q["name"].replace("static_program_check_", "")] = {"verdict": d.get("verdict"), "passed": q["passed"], "open": d.get("open"), "failures": d.get("failures")}
    for t in ("theorem1", "proposition2"):
        if st[t]["verdict"] != full[t] or st[t]["passed"] != full["verified_for_every_input"][t]: raise SystemExit(f"REFUSED: the record's {t} and the check's report disagree")
    return rec, full, st


def compare(a):
    import numpy as np
    state = tree_state(); common, harvest = driver(); import inventory
    sys.path.insert(0, str(EARLY / "tree/tests/identity")); sys.path.insert(1, str(EARLY / "scripts"))
    import identity_digests as ID; from canon import as_executed, by_part, LAZY
    cell = cells()[a.key]; out, ref = ROOT / "rows" / a.key, cell["record"]; ses = json.loads((out / "session.json").read_text()); work, src = Path(ses["working_directory"]), the_run(cell); lif = ".T-LIF." in a.key
    res = {"key": a.key, "network": cell["network"], "column": cell["column"], "record": ses["record"], "row_of_record": str(ref), "tree": state, "changes_to_the_document": ses["changes"], "scripts": ses["scripts"], "comparison_script_sha256": sha(__file__)}

    rec, full, st = verdict(work); res["static_check"] = st; res["verified_for_every_input"] = bool(st["theorem1"]["passed"] and str(st["theorem1"]["verdict"]).startswith("verified for every input against the IR at unbounded geometry"))

    old = json.loads((ref / "result.json").read_text()); m = harvest.load_mapping(ses); census = harvest.mapping_census(m); s, orec = rec["schedule"], json.loads((src / "deployment_record.json").read_text())["schedule"]
    keys = ("physical_cores", "physical_cores_max_stage", "listed_cores", "neural_stages", "compute_stages", "segments_scheduled", "passes_per_segment", "max_passes")
    res["plan"] = {k: {"new": census[k], "record": old["deployment"].get(k), "equal": census[k] == old["deployment"].get(k)} for k in keys}
    for k in ("pass_count", "reprogram_passes", "params_reloaded"): res["plan"][k] = {"new": s.get(k), "record": orec.get(k), "equal": s.get(k) == orec.get(k)}
    dc = json.loads((work / "Model Configuration.platform_constraints_resolved.json").read_text())["cores"]; oc = json.loads((src / "Model Configuration.platform_constraints_resolved.json").read_text())["cores"]
    res["plan"]["cores_declared"] = {"new": sum(c["count"] for c in dc), "record": sum(c["count"] for c in oc), "equal": sum(c["count"] for c in dc) == sum(c["count"] for c in oc)}
    res["plan_equal"] = all(v["equal"] for v in res["plan"].values())

    start = json.loads((out / "start.json").read_text()); res["network_state"] = {"new": start["network"].get("state_sha256"), "record": start["recorded_network"].get("state_sha256")}; res["network_equal"] = start["network"].get("state_sha256") == start["recorded_network"].get("state_sha256") and bool(start["network"].get("present"))
    res["resolved_platform_differs_at"] = sorted(start["resolved_platform_differs_at"]); drop = ID.WALL_KEYS | LAZY; res["digests"], res["equal"], res["differences"] = {}, {}, {}
    stored = json.loads((ref / "digests.json").read_text())["digests"] if cell["kind"] == "early" else None
    def load(run, f):
        with open(run / f, "rb") as h: o = harvest._ProgramUnpickler(h).load()
        return o["ir"] if isinstance(o, dict) and "ir" in o else o
    for name, f in (("ir_unbounded", "Soft Core Mapping.ir_graph_unbounded.pickle"), ("ir", "Soft Core Mapping.ir_graph.pickle"), ("program", "hybrid_mapping.pickle")):
        o = load(work, f); o = as_executed(o) if name == "program" and lif else o; d = by_part(o, ID); q = None
        if stored: w = stored[name]
        else: q = load(src, f); q = as_executed(q) if name == "program" and lif else q; w = by_part(q, ID)
        res["digests"][name] = {"new": d["sha256"], "record": w["sha256"]}; res["equal"][name] = d["sha256"] == w["sha256"]
        if d["sha256"] != w["sha256"] and "host_kernel_evaluation" in ses["changes"]:
            from mimarsinan.mapping.support.host_kernel_evaluation import _host_ops
            n = sum(op.params.pop("host_kernel_evaluation", None) is not None for op in _host_ops(o)); v = by_part(o, ID); res.setdefault("equal_apart_from_the_declared_key", {})[name] = {"host_operations": n, "sha256": v["sha256"], "equal": v["sha256"] == w["sha256"]}
            if v["sha256"] == w["sha256"]: continue
        if d["sha256"] != w["sha256"]:
            res["differences"][name] = {"top_level_fields": sorted(k for k in set(d.get("fields", {})) | set(w.get("fields", {})) if d.get("fields", {}).get(k) != w.get("fields", {}).get(k))}
            if name != "program":
                q = q if q is not None else load(src, f); res["differences"][name].update(node_differences(q, o, ID, drop))
        del o, q

    x, y = harvest.e01_inputs(inventory.member(a.key.split(".")[0])); ro = np.load(ref / "packed_fp64.npy"); lo, parts = 0, []
    for p in sorted((out / "parts").glob("outputs_*.npy")):
        l, h = map(int, p.stem.split("_")[1:])
        if l != lo: raise SystemExit(f"REFUSED: {p} does not continue at image {lo}")
        parts.append(np.load(p)); lo = h
    res["outputs"] = {"executor": "the row driver's, batches of 8, the first images of the development split", **differ(np.concatenate(parts), ro[:lo])}
    c = out / "census_outputs.npy"
    if c.exists():
        ids = {hashlib.sha256(v.numpy().astype("float32").tobytes()).hexdigest(): i for i, v in enumerate(x)}; at = np.array([ids[h] for h in np.load(out / "census_input_sha.npy")]); v = np.load(c); w = ro[at]
        if v.shape != w.shape: raise SystemExit(f"REFUSED: the pipeline's read has the shape {v.shape}, the record {w.shape}")
        res["outputs_of_the_pipelines_own_read"] = {"distinct_images": int(len(set(at.tolist()))), **differ(v, w), "correct": int((v.argmax(1) == y[at]).sum()), "correct_in_the_record": int((w.argmax(1) == y[at]).sum())}
        if lif: res["outputs_of_the_pipelines_own_read"]["note"] = "this read decodes the last window counts to values, the record holds the counts: classes are compared, outputs are not"
    hc = harvest.host_condition(rec); res["host_condition"] = {k: hc.get(k) for k in ("status", "program_host_ops", "verdict")}
    res["sampled_gates"] = {k: v for k, v in harvest._pipeline_certificates((out / "pipeline_stdout.log").read_text().splitlines(), rec).items() if k in ("K4_value_parity_gate", "K5_value_twin_certificate")}
    res.update(static_check_seconds=round(full["wall_s"], 1), program_file=str(work / "hybrid_mapping.pickle"), program_file_sha256=sha(work / "hybrid_mapping.pickle"), session_s=ses["wall_s"], session_peak_gb=ses["peak_gb"], folder=str(out))
    write(out / "t3.json", res); print(json.dumps(res, indent=1, default=str)[:9000]); return 0


def newrow(a):
    ""
    import numpy as np
    state = tree_state(); common, harvest = driver(); sys.path.insert(0, str(EARLY / "tree/tests/identity")); sys.path.insert(1, str(EARLY / "scripts"))
    import identity_digests as ID; from canon import LAZY, as_executed, by_part
    key = NEW_BUILD; cell = cells()[key]; b0 = cells()["C1.T-LIF.a.B0.256x256"]; twin = EARLY / "rows" / "C1.T-LIF.at.W05c.256x256"; out = ROOT / "rows" / key; ses = json.loads((out / "session.json").read_text()); work, src = Path(ses["working_directory"]), the_run(b0)
    r, q = json.loads((out / "result.json").read_text()), json.loads((b0["record"] / "result.json").read_text()); t = json.loads((twin / "result.json").read_text()); rec, full, st = verdict(work); s = rec["schedule"]
    trec = json.loads((next((EARLY / "runs" / twin.name).glob("*_deployment_run")) / "deployment_record.json").read_text())["schedule"]
    res = {"key": key, "network": cell["network"], "column": cell["column"], "record": ROOT == RECORD, "row_of_record": str(b0["record"]), "tree": state, "scripts": scripts(), "static_check": st,
           "verified_for_every_input": bool(st["theorem1"]["passed"] and str(st["theorem1"]["verdict"]).startswith("verified for every input against the IR at unbounded geometry"))}
    d, w = r["deployment"], t["deployment"]; res["plan_note"] = "record = the fine-tuned network on the same 36 cores (half_weights)"
    res["plan"] = {k: {"new": d.get(k), "record": w.get(k), "equal": d.get(k) == w.get(k)} for k in ("physical_cores", "physical_cores_max_stage", "listed_cores", "neural_stages", "compute_stages", "passes_per_segment", "max_passes")}
    for k in ("pass_count", "reprogram_passes", "params_reloaded"): res["plan"][k] = {"new": s.get(k), "record": trec.get(k), "equal": s.get(k) == trec.get(k)}
    res["plan"]["cores_declared"] = {"new": ses["declared_count"], "record": 36, "equal": ses["declared_count"] == 36}; res["plan_equal"] = all(v["equal"] for v in res["plan"].values())
    x, y = np.load(out / "packed_fp64.npy"), np.load(b0["record"] / "packed_fp64.npy")
    if x.shape != y.shape or len(x) != 5000: raise SystemExit(f"REFUSED: outputs {x.shape} against {y.shape}")
    res["outputs"] = {"executor": "the row driver's, batches of 8, all development images, against the single-pass row of record", **differ(x, y), "digest": common.sha256_array(x), "record_digest": common.sha256_array(y)}
    n, o = harvest.tuned_network(work), harvest.tuned_network(src); res["network_state"] = {"new": n.get("state_sha256"), "record": o.get("state_sha256")}; res["network_equal"] = n.get("state_sha256") == o.get("state_sha256") and bool(n.get("present")); res["digests"], res["equal"], res["differences"] = {}, {}, {}
    def load(run):
        with open(run / "Soft Core Mapping.ir_graph_unbounded.pickle", "rb") as h: v = harvest._ProgramUnpickler(h).load()
        return v["ir"] if isinstance(v, dict) and "ir" in v else v
    a_, b_ = load(work), load(src); da, db = by_part(a_, ID), by_part(b_, ID); res["digests"]["ir_unbounded"] = {"new": da["sha256"], "record": db["sha256"]}; res["equal"]["ir_unbounded"] = da["sha256"] == db["sha256"]
    if da["sha256"] != db["sha256"]: res["differences"]["ir_unbounded"] = node_differences(b_, a_, ID, ID.WALL_KEYS | LAZY)
    with open(work / "hybrid_mapping.pickle", "rb") as h: m = harvest._ProgramUnpickler(h).load()
    res["digests"]["program"] = {"new": by_part(as_executed(m), ID)["sha256"], "record": None}
    res["correct"] = {"new": r["K9"]["correct"], "record": q["K9"]["correct"]}; hc = harvest.host_condition(rec); res["host_condition"] = {k: hc.get(k) for k in ("status", "program_host_ops", "verdict")}; res["window_count_gate"] = r.get("K7_window_counts")
    res.update(static_check_seconds=round(full["wall_s"], 1), program_file=str(work / "hybrid_mapping.pickle"), program_file_sha256=sha(work / "hybrid_mapping.pickle"), session_s=round(ses["wall_s"]), session_peak_gb=round(ses["peak_rss_kb"] / 1e6, 1), folder=str(out))
    write(out / "t3.json", res); print(json.dumps(res, indent=1, default=str)[:9000]); return 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("session", session), ("outputs", outputs), ("compare", compare)):
        s = sub.add_parser(n); s.add_argument("--key", required=True); s.set_defaults(f=f)
        if n == "outputs": s.add_argument("--lo", type=int, default=0); s.add_argument("--hi", type=int, default=64)
    sub.add_parser("newrow").set_defaults(f=newrow)
    a = ap.parse_args(); return a.f(a)


if __name__ == "__main__": sys.exit(main())
