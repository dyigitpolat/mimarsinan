""
import sys, os, json, time, hashlib, copy, pickle, gc, argparse, traceback, contextlib, io, shutil, resource, platform as host
from pathlib import Path
sys.dont_write_bytecode = True
T = Path(os.environ["T"]); HR = os.environ.get("HOMEROOT", "/home/user"); R = Path(HR) / "scratch/revision"
sys.path.insert(0, str(R / "exploration_deployments")); import lib5 as V
import numpy as np, torch
X = V.X; torch.set_num_threads(1)
START = V.START
SCHEDULE = ("max_schedule_passes", "pipelined_multiplexing", "carry_buffer_bytes", "layer_replication", "layer_copies", "wavefront_group_cores", "wavefront_group_ends", "batch_pipeline_slots", "carry_input_slots")
clock = lambda: (time.process_time(), time.time())
class Rec(dict):
    def __init__(s, path, **k): super().__init__(k); s.path = Path(path); s["steps"] = {}; s["peak_gb"] = {}; s["host"] = host.node(); s["started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); s.t0 = clock(); s.save()
    def save(s): s.path.parent.mkdir(parents=True, exist_ok=True); s["process"] = [b - a for a, b in zip(s.t0, clock())]; X.write_json(s.path, s)
    def step(s, name, work):
        gc.collect(); s["running"] = name; s.save(); a = clock(); v = work(); b = clock(); s["steps"][name] = [b[0] - a[0], b[1] - a[1]]; s["peak_gb"][name] = V.rss(); s.pop("running"); s.save()
        print(time.strftime("%H:%M:%S"), name, [round(q, 2) for q in s["steps"][name]], V.rss(), "GB", flush=True); return v
sha = lambda a: V.sha_array(a)

def maps_of():
    return {m["name"]: m for m in json.loads((T / "out/maps.json").read_text())}
def base_document(m):
    doc = copy.deepcopy(X.Case("C1", X.TRAINED_CHIP).document) if m["row"] == "exp1:C1" else json.loads(Path(m["row"]).read_text())
    pc = doc["platform_constraints"]
    if m["row"] == "exp1:C1":
        pc.pop("pipelined_multiplexing", None); pc.update({"max_schedule_passes": X.PASS_BUDGET, "position_multiplexing": True, "split_wide_layers": True})
    else:
        lanes = pc["target_overrides"]["onchip_arithmetic"]["value"]["classes"]; q = X.E2E / f"routeb/rows_r20/C1.T-INT.b.{'B5L' if 'P' in lanes else 'B5m'}.256x64/quantizer_state.json"
        doc["deployment_parameters"]["model_config"] = {"depth": "R18", "width": 1.0}
        pc["quantizer_state"] = {"file": str(q), "sha256": V.sha_file(q)}
    if m["bank"]: pc["reduction_core_banks"] = True
    if "P" not in (pc["target_overrides"].get("onchip_arithmetic") or {"value": {"classes": ["P"]}})["value"]["classes"]: doc["deployment_parameters"]["host_kernel_evaluation"] = "per_sample"
    doc["deployment_parameters"]["weight_source"] = str(R / "half_weights/runs/C1.T-INT.b.W05.256x256/weights_module_state.pt"); doc["datasets_path"] = str(Path(HR) / "data/cifar100_train_only")
    pc["target_overrides"]["cores"]["value"] = [{"count": m["cores"], "has_bias": True, "max_axons": m["axons"], "max_neurons": m["neurons"]}]
    return doc
def plan_document(m, r):
    doc = base_document({**m, "row": r["row"]}); pc = doc["platform_constraints"]
    if r["driver"] == "exp1": pc.update(X.ORDERS[r["keys"]["order"]])
    else: pc.update(r["keys"]); pc.setdefault("carry_input_slots", 16)
    pc["target_overrides"]["cores"]["value"][0]["count"] = r["N"]; return doc
def closed(doc, work, name):
    doc["generated_files_path"] = str(work); doc["experiment_name"] = name; return doc
def do_map(a):
    m = maps_of()[a.what]; D = Path(a.out) / m["name"]; rec = Rec(D / "map.json", format="time-map/1", map=m)
    shutil.rmtree(D / "run", ignore_errors=True); doc = closed(base_document(m), D / "run", f"map_{m['name']}"); X.write_json(D / "document.json", doc)
    pipe = mapped_timed(rec, doc); work = Path(pipe.working_directory)
    ir, free = V.entry(pipe, "ir_graph"), V.entry(pipe, "ir_graph_unbounded")
    if free.get("ir") is None: raise RuntimeError(f"no mapping without core limits: {free.get('note')}")
    for n in ("ir_graph", "ir_graph_unbounded"): shutil.copy2(work / f"{START}.{n}.pickle", D / f"{n}.pickle")
    rec["files"] = {n: V.sha_file(D / f"{n}.pickle") for n in ("ir_graph", "ir_graph_unbounded")}; rec["soft_cores"] = len(ir.get_neural_cores()); rec["soft_cores_without_limits"] = len(free["ir"].get_neural_cores())
    shutil.rmtree(D / "run", ignore_errors=True); rec["ended"] = "complete"; rec.save()
HOSTPOOL = T / "recorded_host_pool"
def do_prepare(a):
    ""
    m = maps_of()[a.what]; rec = Rec(HOSTPOOL / "prepare.json", format="time-prepare/1", map=m); pipe = V.session_of(closed(base_document(m), HOSTPOOL, "host_pool")).pipeline; rec["steps_run"] = [n for n, _ in pipe.steps]
    rec.step("steps before Soft Core Mapping", lambda: pipe.run(stop_step="Normalization Fusion")); rec["working_directory"] = pipe.working_directory; rec["ended"] = "complete"; rec.save()
def mapped_timed(rec, doc):
    ""
    keep = {}
    class Shim(dict):
        def __setitem__(s, k, v): keep[k] = v
    own = V.session_of
    def session(d):
        s = own(d); pipe = s.pipeline; run_from = pipe.run_from
        def timed(start, **k): return rec.step("M", lambda: run_from(start, **k)) if start == START else run_from(start, **k)
        pipe.run_from = timed; return s
    V.session_of = session
    if "P" not in (doc["platform_constraints"]["target_overrides"].get("onchip_arithmetic") or {"value": {"classes": ["P"]}})["value"]["classes"]: V.RECORDED = {**V.RECORDED, "C1": HOSTPOOL}
    try: pipe = V.mapped(Shim(), "C1", doc)
    finally: V.session_of = own
    rec["recorded_network"] = keep.get("recorded_network"); return pipe
def load_maps(name, maps):
    D = Path(maps) / name; ir = pickle.loads((D / "ir_graph.pickle").read_bytes()); free = pickle.loads((D / "ir_graph_unbounded.pickle").read_bytes()); return ir, free
def flow_of(program, device):
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC as A
    return ValueHybridCoreFlow(program, device=device or A.device, dtype=A.core_dtype), A
def run(program, x, batch, device=None):
    flow, A = flow_of(program, device); out = []
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for i in range(0, len(x), batch): out.append(flow(x[i:i + batch].to(A.input_dtype)).double().cpu())
    return torch.cat(out).numpy()
def identity(free):
    from mimarsinan.mapping.packing.hybrid_hardcore_mapping import build_identity_hybrid_mapping
    return build_identity_hybrid_mapping(ir_graph=free["ir"])
def differ(a, b): return dict(outputs=int(a.size), differ=int((a != b).sum()), classes_differ=int((a.argmax(1) != b.argmax(1)).sum()), max_abs=float(np.abs(a - b).max()) if a.size else 0.0)
RECORDED = R / "half_weights/rows/C1.T-INT.b.W05.256x256/packed_fp64.npy"
def built(rec, a, r):
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    m = maps_of()[r["map"]]; work = Path(a.work) / f"p{r['id']}_{os.getpid()}"; doc = closed(plan_document(m, r), work, f"time_{r['id']}")
    pipe = rec.step("set-up: document", lambda: (lambda p: (p.run(stop_step="Model Configuration"), p)[1])(V.session_of(doc).pipeline)); resolved = pipe.cache.get("Model Configuration.platform_constraints_resolved")
    ir, free = rec.step("set-up: load the mappings", lambda: load_maps(r["map"], a.maps)); w = clock()
    def build():
        with contextlib.redirect_stdout(io.StringIO()): return X.by_name(lambda: build_hybrid_mapping_for_pipeline(ir, resolved, pipeline_config=pipe.config), "build")
    program = rec.step("B", build); return pipe, resolved, ir, free, program, clock()[1] - w[1], work
def do_plan(a):
    r = {q["id"]: q for q in json.loads((T / "out/plan_requests.json").read_text())}[int(a.what)]; O = Path(a.out); rec = Rec(O / f"plan_{r['id']}.json", format="time-plan/1", request=r["id"], plan=r["plan"], digest=r["digest"], N=r["N"], map=r["map"], src=r["src"], batch=a.batch, sample=a.sample, images=a.images)
    pipe, resolved, ir, free, program, wall, work = built(rec, a, r); neural = [s for s in program.stages if s.kind == "neural"]
    rec["built"] = dict(stages=len(program.stages), passes=len(neural), cores=sum(len(s.hard_core_mapping.cores) for s in neural), host_operations=sum(s.kind != "neural" for s in program.stages))
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes
    rows = mapping_program_passes(program).rows; per = [(len(q.core_cells), int(sum(q.core_cells)), bool(q.resident)) for q in rows]; rec["built"]["loading_passes"] = sum(not q[2] for q in per); rec["built"]["cells_loaded"] = sum(q[1] for q in per if not q[2]); rec["built"]["widest_pass"] = max(q[0] for q in per); rec["built"]["mapped_passes"] = len(rows)
    rec["as_planned"] = {k: rec["built"][b] == r["facts"][k] for k, b in (("passes", "mapped_passes"), ("loading_passes", "loading_passes"), ("widest_pass", "widest_pass"), ("cells_loaded", "cells_loaded"))}; del rows, per, neural
    x, y = V.images("C1"); x, y = x[:a.images], y[:a.images]; s = min(a.sample, a.images)
    if not a.no_static:
        from mimarsinan.pipelining.core.gates.static_program_gate import run_static_program_check
        def static():
            with contextlib.redirect_stdout(io.StringIO()): return run_static_program_check(pipe, ir, program, cores=resolved["cores"], compile_wall_s=wall, unbounded_ir=free["ir"], law_inputs=free.get("law_inputs"))
        report, records = rec.step("S", static)
        if report is None: raise RuntimeError(f"the static check did not run: {records[0]}")
        rec["static"] = dict(theorem1=report.theorem1, verified={t: bool(report.verified_for_every_input(t)) for t in ("theorem1", "proposition2")}, open={t: report.open_reasons(t) for t in ("theorem1", "proposition2")}, failures=report.failures_by_condition()); rec["counts"] = {k: v for k, v in dict(report.counts).items() if isinstance(v, (int, float))}; del report, records
    del ir; V.release()
    got = rec.step("C, deployment", lambda: run(program, x[:s], a.batch))
    reference = rec.step("C, reference: build", lambda: identity(free)); want = rec.step("C, reference: run", lambda: run(reference, x[:s], a.ref_batch)); del reference, free; V.release()
    rec["sampled run"] = differ(got, want)
    if not a.no_eval:
        out = rec.step("E", lambda: run(program, x, a.batch)); O.mkdir(parents=True, exist_ok=True); np.save(O / f"plan_{r['id']}.outputs.npy", out); rec["outputs_sha256"] = sha(out); rec["correct"] = int((out.argmax(1) == y).sum())
        rec["against the recorded outputs"] = differ(out, np.load(RECORDED)[:a.images]); rec["sample equals evaluation"] = bool((out[:s] == got).all())
    shutil.rmtree(work, ignore_errors=True); rec["ended"] = "complete"; rec.save()
def do_ref(a):
    rec = Rec(Path(a.out) / f"ref_{a.what}.json", format="time-ref/1", map=a.what, batch=a.batch, images=a.images); _ir, free = load_maps(a.what, a.maps); del _ir
    x, y = V.images("C1"); x, y = x[:a.images], y[:a.images]; p = rec.step("reference: build", lambda: identity(free)); out = rec.step("E of the reference", lambda: run(p, x, a.batch))
    np.save(Path(a.out) / f"ref_{a.what}.outputs.npy", out); rec["outputs_sha256"] = sha(out); rec["correct"] = int((out.argmax(1) == y).sum()); rec["against the recorded outputs"] = differ(out, np.load(RECORDED)[:a.images]); rec["ended"] = "complete"; rec.save()
def do_tune(a):
    r = {q["id"]: q for q in json.loads((T / "out/plan_requests.json").read_text())}[int(a.what)]; rec = Rec(Path(a.out) / f"tune_{r['id']}{a.tag}.json", format="time-tune/1", request=r["id"], images=a.images)
    pipe, resolved, ir, free, program, wall, work = built(rec, a, r); x, _ = V.images("C1"); ref = identity(free)
    if a.save: pickle.dump((program, ref), open(a.save, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    for b in map(int, a.batches.split(",")):
        n = min(max(a.images, b), len(x)); got = rec.step(f"deployment, batch {b}, {n} images", lambda: run(program, x[:n], b)); assert (got == np.load(RECORDED)[:n]).all()
        rec.step(f"reference, batch {b}, {n} images", lambda: run(ref, x[:n], b))
    shutil.rmtree(work, ignore_errors=True); rec["ended"] = "complete"; rec.save()
def do_gpu(a):
    ""
    r = {q["id"]: q for q in json.loads((T / "out/plan_requests.json").read_text())}[int(a.what)]; rec = Rec(Path(a.out) / f"gpu_{r['id']}{a.tag}.json", format="time-gpu/1", request=r["id"], plan=r["plan"], slots=r["slots"], gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    pipe, resolved, ir, free, program, wall, work = built(rec, a, r); x, y = V.images("C1"); ref = identity(free); want = np.load(RECORDED); dev = "cuda:0"; torch.ones(8, dtype=torch.float64, device=dev).sum().item()
    def go(p, n, b):
        torch.cuda.synchronize(); out = run(p, x[:n], b, dev); torch.cuda.synchronize(); return out
    rec["first run, 64 images"] = differ(rec.step("deployment, first run, 64 images", lambda: go(program, 64, 64)), want[:64]); best = None
    for b in map(int, a.batches.split(",")):
        n = max(1000, b); out = rec.step(f"deployment|{b}|{n}", lambda: go(program, n, b)); d = rec[f"differ at batch {b}"] = differ(out, want[:n]); t = rec["steps"][f"deployment|{b}|{n}"][1] / n
        if best is None or t < best[1]: best = (b, t)
        rec["memory_gb"] = torch.cuda.max_memory_allocated() / 2**30; rec.save()
    b = rec["batch"] = best[0]; torch.cuda.empty_cache()
    rec.step("C, deployment", lambda: go(program, 512, b)); rec.step("C, reference: run", lambda: go(ref, 512, min(b, 512))); out = rec.step("E", lambda: go(program, 5000, b)); rec["against the recorded outputs"] = differ(out, want); rec["correct"] = int((out.argmax(1) == y).sum())
    out = rec.step("E of the reference", lambda: go(ref, 5000, b)); rec["reference against the recorded outputs"] = differ(out, want); np.save(Path(a.out) / f"gpu_{r['id']}{a.tag}.outputs.npy", out)
    shutil.rmtree(work, ignore_errors=True); rec["ended"] = "complete"; rec.save()
def do_load(a):
    ""
    r = {q["id"]: q for q in json.loads((T / "out/plan_requests.json").read_text())}[int(a.what)]; rec = Rec(Path(a.out) / f"load_{r['id']}{a.tag}.json", format="time-load/1", request=r["id"], slots=r["slots"], processes=a.group)
    pipe, resolved, ir, free, program, wall, work = built(rec, a, r); x, _ = V.images("C1"); ref = identity(free); want = np.load(RECORDED)
    def meet(name):
        d = Path(a.meet) / name; d.mkdir(parents=True, exist_ok=True); (d / a.tag).write_text(""); t = time.time()
        while len(list(d.iterdir())) < a.group and time.time() - t < 3600: time.sleep(1)
    from mimarsinan.pipelining.core.gates.static_program_gate import run_static_program_check
    def static():
        with contextlib.redirect_stdout(io.StringIO()): return run_static_program_check(pipe, ir, program, cores=resolved["cores"], compile_wall_s=wall, unbounded_ir=free["ir"], law_inputs=free.get("law_inputs"))
    meet("S")
    if not a.no_static: report, _r = rec.step("S", static); assert report.verified_for_every_input("theorem1"); del report
    run(program, x[:16], 16)
    for b in map(int, a.batches.split(",")):
        n = max(b * r["slots"], a.images if b >= 32 else a.images // 4); meet(f"d{b}"); got = rec.step(f"deployment|{b}|{n}", lambda: run(program, x[:n], b * r["slots"])); assert (got == want[:n]).all()
        if not a.no_eval: meet(f"r{b}"); got = rec.step(f"reference|{b}|{n}", lambda: run(ref, x[:n], b)); assert (got == want[:n]).all()
    shutil.rmtree(work, ignore_errors=True); rec["ended"] = "complete"; rec.save()
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("what"); p.add_argument("out"); p.add_argument("--maps"); p.add_argument("--batch", type=int, default=8); p.add_argument("--ref-batch", type=int, default=64); p.add_argument("--images", type=int, default=5000); p.add_argument("--sample", type=int, default=512); p.add_argument("--work", default=str(T / "tmp/work")); p.add_argument("--batches", default="8,32,64,128"); p.add_argument("--no-static", action="store_true"); p.add_argument("--no-eval", action="store_true"); p.add_argument("--tag", default=""); p.add_argument("--save"); p.add_argument("--group", type=int, default=1); p.add_argument("--meet")
    a = p.parse_args(); {"map": do_map, "prepare": do_prepare, "plan": do_plan, "ref": do_ref, "tune": do_tune, "load": do_load, "gpu": do_gpu}[a.cmd](a)
