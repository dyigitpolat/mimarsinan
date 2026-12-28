""
import argparse, contextlib, hashlib, json, pickle, resource, shutil, sys, tempfile, time
from pathlib import Path
W = Path("records/revision/half_weights")
ap = argparse.ArgumentParser(); ap.add_argument("--row", required=True); ap.add_argument("--tree", default=str(W / "tree"))
ap.add_argument("--from", dest="start", default="network", choices=("network", "ir")); ap.add_argument("--prefix", action="store_true"); ap.add_argument("--out", default=None); a = ap.parse_args()
sys.path.insert(0, str(W / "scripts")); sys.path.insert(0, str(W / "tree" / "tests" / "identity"))
import identity_digests as ID
from canon import by_part, as_executed
sys.path.insert(0, "records/e2e/driver")
import common, e01_provider, e2e_members, harvest
import mimarsinan, torch
torch.set_num_threads(1)
assert str(Path(mimarsinan.__file__).resolve()).startswith(str(Path(a.tree).resolve())), mimarsinan.__file__
from mimarsinan.pipelining.core.engine import pipeline_resume
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
from mimarsinan.pipelining.session import PipelineSession
row = W / "rows" / a.row; run = Path(json.loads((row / "session.json").read_text())["working_directory"])
want = json.loads((row / "digests.json").read_text())["digests"]; t0 = time.time()
rec = {"row": a.row, "tree": a.tree, "from": a.start, "equal": {}, "digests": {}}
work = Path(tempfile.mkdtemp(prefix=f"replan_{a.row}_", dir=W / "tmp"))
def judge(name, obj):
    d = by_part(obj, ID); w = want[name]; rec["digests"][name] = d["sha256"]; rec["equal"][name] = d["sha256"] == w["sha256"]
    if d["sha256"] != w["sha256"]: rec.setdefault("fields_differ", {})[name] = sorted(k for k in set(d.get("fields", {})) | set(w.get("fields", {})) if d.get("fields", {}).get(k) != w.get("fields", {}).get(k))
def pickled(o): return pickle.loads(pickle.dumps(o))
try:
    doc = json.loads((run / "_RUN_CONFIG" / "config.json").read_text()); doc["_working_directory"] = str(work)
    if a.start == "network":
        if a.prefix:
            s = PipelineSession.from_config(json.loads(json.dumps(doc)), sealed_paths=common.SEALED_PATHS); pipe = s.pipeline
            pipe.run(stop_step="Normalization Fusion"); rec["equal"]["fused_network"] = harvest.tuned_network(work)["state_sha256"] == harvest.tuned_network(run)["state_sha256"]
        else:
            s = PipelineSession.from_config(json.loads(json.dumps(doc)), sealed_paths=common.SEALED_PATHS); pipe = s.pipeline; pipe.set_up_requirements()
            names = [n for n, _ in pipe.steps]; i = names.index("Soft Core Mapping"); writers = pipeline_resume._writer_indices(pipe)
            need = {k for _, k in pipeline_resume.unmet_requirements(pipe, i, i, writers, set())}
            meta = json.loads((run / "metadata.json").read_text()); keep = {k: v for k, v in meta.items() if k in need or k.startswith("__")}
            for k, (st, fn) in keep.items():
                src = Path(pipe.cache.LOAD_STORE_STRATEGIES[st](fn).path(str(run))); shutil.copy2(src, work / src.name)
            (work / "metadata.json").write_text(json.dumps(keep)); pipe.load_cache(); rec["loaded"] = sorted(keep)
        pipe.run_from("Soft Core Mapping", stop_step="Soft Core Mapping")
        get = lambda suffix: next(v[0] for k, v in pipe.cache.cache.items() if k.endswith("." + suffix))
        ir, plat = get("ir_graph"), get("platform_constraints_resolved"); judge("ir_unbounded", pickled(get("ir_graph_unbounded")["ir"])); judge("ir", pickled(ir)); config = pipe.config
    else:
        with open(run / "Soft Core Mapping.ir_graph.pickle", "rb") as f: ir = pickle.load(f)
        plat = json.loads((run / "Model Configuration.platform_constraints_resolved.json").read_text())
        s = PipelineSession.from_config(json.loads(json.dumps(doc)), sealed_paths=common.SEALED_PATHS); config = s.pipeline.config
    t = time.time(); program = build_hybrid_mapping_for_pipeline(ir, plat, pipeline_config=config); rec["build_s"] = round(time.time() - t, 1); judge("program", (as_executed if ".T-LIF." in a.row else lambda o: o)(pickled(program)))
finally: shutil.rmtree(work)
rec.update(wall_s=round(time.time() - t0, 1), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), all_equal=all(rec["equal"].values()))
text = json.dumps(rec, indent=1); print("REPLAN", text); (Path(a.out) if a.out else row / f"replan_{a.start}.json").write_text(text); sys.exit(0 if rec["all_equal"] else 1)
