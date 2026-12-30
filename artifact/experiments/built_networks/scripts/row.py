""
from __future__ import annotations
import argparse, copy, gc, hashlib, json, os, subprocess, sys, time, types
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from nets import *
E2E = Path("records/e2e"); DRIVER = E2E / "driver"
WT, ROOT = Path(os.environ["WT"]).resolve(), Path(os.environ["ROOT"]).resolve()
COMMIT = (DP / "COMMIT").read_text().strip()
CHANNELS = B3 / "scripts/e2e_members_channels.py"; CHANNELS_SHA = "3f1e478797961102c158555acf6161a812b21b2ab33437496cdb07d0f3ca5c68"
RECORD = (DP / "run").resolve(); STEP = "Hard Core Mapping"; BATCH = 64


def tree_state():
    git = lambda *a: subprocess.run(["git", "--no-optional-locks", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    s = {"tree": str(WT), "commit": git("rev-parse", "HEAD"), "tags": git("tag", "--points-at", "HEAD").split(), "changed_files": git("status", "--porcelain", "--untracked-files=no").splitlines()}
    s["frozen"] = s["commit"] == COMMIT and not [f for f in s["changed_files"] if " src/" in f or f.startswith("src/")]
    if ROOT == RECORD and not s["frozen"]: raise SystemExit(f"REFUSED: a run of record needs {COMMIT} with unchanged sources: {s}")
    return s


def setup(key):
    if key not in KEYS: raise SystemExit(f"REFUSED: {key} is no deployment of the printed table")
    if os.environ.get("E2E_ROWS_ROOT") != str(ROOT / "rows"): raise SystemExit(f"REFUSED: E2E_ROWS_ROOT must be {ROOT / 'rows'}")
    if sha(CHANNELS) != CHANNELS_SHA: raise SystemExit("REFUSED: the patched member builder changed")
    import torch
    torch.set_num_threads(1)
    import mimarsinan
    if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep): raise SystemExit(f"REFUSED: mimarsinan from {mimarsinan.__file__}")
    sys.path.insert(0, str(DRIVER))
    import common
    m = types.ModuleType("e2e_members"); m.__file__ = str(DRIVER / "members/e2e_members.py"); sys.modules["e2e_members"] = m
    exec(compile(CHANNELS.read_text(), str(CHANNELS), "exec"), m.__dict__)
    import inventory, declarations, configs, harvest
    from mimarsinan.mapping.lanes.declaration import lanes_executed
    tag, seed = KEYS[key]; name, prefix, b = NETS[tag][:3]; doc, path, digest, man = document(tag, seed); B, cores = man["expected"]["inputs_per_run"], man["expected"]["declared_cores"]; f, s, dev, rec = checkpoint(tag, seed)
    cfg = doc["deployment_parameters"]["model_config"]; n = sum(p.numel() for p in m.build_x10ta(cfg["depth"], float(cfg.get("width", 1.0)), 100, cfg.get("channels")).parameters()); want = int(json.loads(rec.read_text())["params"])
    if n != want: raise SystemExit(f"REFUSED: {key} builds {n} parameters, the training record states {want}")
    member = key.split(".")[0]
    inventory.MEMBERS[member] = inventory.Member(member, f"{name} seed {seed}", "e2e_x10ta_resnet", dict(cfg), n, inventory.CNN_NORMALIZATION, None, {"qat": inventory.Checkpoint(str(f), s, dev, "qat", "network_choice or filling_networks, December")})
    params = dict(tag=tag, seed=seed, network=name, document=str(path), document_sha256=digest, manifest=man, doc=doc, checkpoint=str(f), checkpoint_sha256=s, training_count=dev, inputs_per_run=B, cores=cores)
    table = {member: ("256x64", cores, "a plan with shared barriers at a 40 KB buffer", ("B0", b))}
    declarations.DESIGN_BUDGETS = (*declarations.DESIGN_BUDGETS, b); declarations.SCHEDULED = (*declarations.SCHEDULED, b); declarations.MULTIPLEXED = (*declarations.MULTIPLEXED, b)
    declarations.DESIGN_TABLES = {**declarations.DESIGN_TABLES, b: table}; declarations.DESIGN_SOURCES = {**declarations.DESIGN_SOURCES, b: "exploration"}
    declarations.FAMILIES = {**declarations.FAMILIES, ("T-INT", "b"): (*declarations.FAMILIES[("T-INT", "b")], b)}

    def make_config(row, *, footprint=None, weight_source=None, generated_root=None, quantizer_state=None, parity_samples=None, provider=None, **kw):
        d = copy.deepcopy(params["doc"]); d["deployment_parameters"]["weight_source"] = str(weight_source); d["generated_files_path"] = str(generated_root)
        if d["experiment_name"] != row.key.replace(".", "__"): raise SystemExit(f"REFUSED: the plan document names {d['experiment_name']}")
        if quantizer_state is None: d["platform_constraints"].pop("quantizer_state")
        else: d["platform_constraints"]["quantizer_state"] = {"file": str(quantizer_state["file"]), "sha256": str(quantizer_state["sha256"])}
        return d
    declarations.make_config = make_config; harvest._design = lambda row, census: None

    import quantizer_map
    def cnn_document(model, lanes, platform, *, source):
        from mimarsinan.mapping.support.trained_state import TrainedGrid, trained_state_document
        if lanes_executed(platform) is None: raise SystemExit("REFUSED: the plan document executes no lanes")
        graph = torch.fx.symbolic_trace(model).graph; inputs = quantizer_map.input_lanes(model)
        trained = {q: TrainedGrid(float(g["theta"]), float(g.get("shift") or 0.0), bool(g.get("signed")), "floor" if q in inputs else None) for q, g in lanes.items()}
        return trained_state_document(quantizer_map._convert(model, (3, 32, 32), 100, platform).get_mapper_repr(), graph, trained, platform, source=source)
    import torch.fx
    quantizer_map.cnn_document = cnn_document
    return params


def ended(rec, want):
    print(json.dumps({k: rec.get(k) for k in ("row", "status", "error", "steps_run", "step_walls_s", "wall_s", "peak_rss_kb")}, indent=1, default=str)[:5000], flush=True); return 0 if rec.get("status") == want else 1


def prepare(a):
    state = tree_state(); params = setup(a.row); import common, configs, run_row
    row = configs.make_row(*a.row.split(".")); out = common.ROWS / row.key; out.mkdir(parents=True, exist_ok=True)
    common.atomic_write_json(out / "plan.json", {k: v for k, v in params.items() if k != "doc"} | {"record": ROOT == RECORD, "tree": state, "scripts": {p.name: sha(p) for p in sorted(H.glob("*.py"))}})
    run_row.SPLIT["stop_before"] = STEP; return ended(run_row.run(row, ROOT / "runs", None, None), run_row.SPLIT_STATUS)


def build(a):
    tree_state(); setup(a.row); import configs, run_row, parallel, lean
    out = ROOT / "rows" / a.row; log = out / "pipeline_stdout.log"; state = json.loads((out / "split_state.json").read_text())["split"]["log"]; old = log.read_bytes()
    if not (out / "session.json").exists() and len(old) > state["bytes"] and hashlib.sha256(old[:state["bytes"]]).hexdigest() == state["sha256"]:
        (out / f"pipeline_stdout.attempt{1 + len(list(out.glob('pipeline_stdout.attempt*')))}.log").write_bytes(old); log.write_bytes(old[:state["bytes"]])
    (ROOT / "tmp").mkdir(exist_ok=True); (ROOT / "jobs").mkdir(exist_ok=True); lean.install_build(ROOT / "tmp", ROOT / f"jobs/{a.row}.built"); count = parallel.install(a.procs) if a.procs > 1 else None; rec = run_row.resume(configs.make_row(*a.row.split("."))); print("slot-wise runs in children:", count, flush=True); return ended(rec, "ran")


def forked(tasks, procs, run):
    ""
    gc.collect(); gc.freeze(); live, bad, left = {}, [], list(tasks)
    while left or live:
        while left and len(live) < procs:
            t = left.pop(0); sys.stdout.flush(); pid = os.fork()
            if pid == 0:
                code = 1
                try: run(t); code = 0
                except BaseException:
                    import traceback; traceback.print_exc()
                sys.stdout.flush(); sys.stderr.flush(); os._exit(code)
            live[pid] = t
        pid, status = os.waitpid(-1, 0)
        if status: bad.append(live[pid])
        live.pop(pid)
    if bad: raise SystemExit(f"FAILED: {bad}")


def shared(harvest, lean, ses):
    ""
    with lean.shared_reads(): return harvest.load_mapping(ses)


def outputs(a):
    tree_state(); setup(a.row); import lean, numpy as np, torch, common, harvest, inventory
    from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import input_slot_runs, scatter_rows
    from mimarsinan.chip_simulation.value_run import int64_golden
    from mimarsinan.mapping.support.wavefront_stages import program_slots
    s = harvest._session(a.row); start = common.driver_code_sha256(); harvest._same_code_as_session(s, start, "shard"); t0 = time.time(); parts = common.ROWS / a.row / "parts"; tmp = parts / "slots"; tmp.mkdir(parents=True, exist_ok=True)
    x, _ = harvest.e01_inputs(inventory.member(a.row.split(".")[0])); n = a.images or len(x); x = x[:n]; gold = min(a.golden, n); m = shared(harvest, lean, s); slots = program_slots(m.stages); load = time.time() - t0
    flow, dtype, kind, arithmetic = harvest.executor(harvest._row(a.row), harvest._config(a.row), m, parts / "shim"); runs = input_slot_runs(m.stages, n); gruns = input_slot_runs(m.stages, gold)
    if runs == [(None, None)]: runs, gruns, slot_of = [(None, list(range(i, min(n, i + 125)))) for i in range(0, n, 125)], [(None, list(range(i, min(gold, i + 32)))) for i in range(0, gold, 32)], None
    tasks = [("fp64", i) for i in range(len(runs))] + [("int64", i) for i in range(len(gruns))] + [("order", 0)]

    def run(t):
        what, i = t; q = time.time()
        if what == "order":
            from dataclasses import asdict; from mimarsinan.mapping.support.overlap import stated_overlap
            if stated_overlap(m) is None: import chip_order; o, r = chip_order.run(m, x[:min(n, BATCH)].to(dtype), slots); np.save(tmp / "order.npy", o); (tmp / "order.json").write_text(json.dumps(r | {"s": round(time.time() - q)})); print("order", r, flush=True); return
            from mimarsinan.chip_simulation.value_run.batch_execution import run_batch; o, u = run_batch(m, x[:min(n, BATCH)]); o = o.numpy(); u = asdict(u); r = u | dict(most_values_in_the_buffer=u["peak_values"], values_out_per_run=u["values_out"] // u["runs"], values_in_per_run=u["values_in"] // u["runs"], values_left_in_the_buffer=0); np.save(tmp / "order.npy", o); (tmp / "order.json").write_text(json.dumps(r | {"s": round(time.time() - q)})); print("order", r, flush=True); return
        b, rows = (runs if what == "fp64" else gruns)[i]; q = time.time()
        if what == "fp64":
            with torch.no_grad(): out = torch.cat([flow._execute(x[rows[j: j + 125]].to(dtype), retain_state=False, input_slot=b)[0].double() for j in range(0, len(rows), 125)]).numpy()
            np.savez(tmp / f"fp64_{i}.npz", rows=rows, out=out)
        else:
            c, st = int64_golden._run(m, x[rows].double().numpy(), input_slot=b); np.savez(tmp / f"int64_{i}.npz", rows=rows, out=np.asarray(c), steps=np.asarray(st))
        print(what, "slot", b, len(rows), "images", round(time.time() - q, 1), "s", flush=True)
    t1 = time.time(); forked(sorted(tasks, key=lambda t: t[0] != "order"), a.procs, run); wall = time.time() - t1
    f = [np.load(tmp / f"fp64_{i}.npz") for i in range(len(runs))]; g = [np.load(tmp / f"int64_{i}.npz") for i in range(len(gruns))]
    out = scatter_rows([(list(z["rows"]), z["out"]) for z in f], n); codes = scatter_rows([(list(z["rows"]), z["out"]) for z in g], gold); steps = g[0]["steps"]
    if sorted(r for z in f for r in z["rows"]) != list(range(n)) or any(not np.array_equal(z["steps"], steps) for z in g): raise SystemExit("REFUSED: the parts do not cover the images, or the output steps differ")
    if ROOT != RECORD and a.check:
        with torch.no_grad(): one = flow(x[:a.check].to(dtype)).double().numpy()
        c1, s1 = int64_golden.run_golden(m, x[:min(gold, 16)].double().numpy()); print(json.dumps({"one_call_of_the_executor_differs": int((one != out[:a.check]).sum()), "one_call_of_the_reference_differs": int((np.asarray(c1) != codes[:len(c1)]).sum())}), flush=True)
    np.save(parts / f"packed_fp64_{0:05d}_{n:05d}.npy", out); np.save(parts / f"golden_codes_{0:05d}_{gold:05d}.npy", codes); np.save(parts / f"golden_steps_{0:05d}_{gold:05d}.npy", steps)
    common.refuse_if_changed(start, "outputs"); order = json.loads((tmp / "order.json").read_text()) | {"differ_from_the_run_input_by_input": int((np.load(tmp / "order.npy") != out[:min(n, BATCH)]).sum())}; rec = {"lo": 0, "hi": n, "executor": kind, "run_in_pass_order": order, "deployed_arithmetic": arithmetic.line(), "input_slots": slots, "stages": len(m.stages), "images_per_slot": [len(r) for _b, r in runs], "times": {"load_s": load, "packed_fp64_s": wall, "golden_s": 0.0}, "peak_rss_kb": common.peak_rss_kb(), "driver_code_listing_sha256": common.listing_sha256(start)}
    common.atomic_write_json(parts / f"shard_{0:05d}_{n:05d}.json", rec); print(json.dumps(rec), flush=True); return 0


def ref(a):
    ""
    tree_state(); setup(a.row); import pickle, numpy as np, torch, common, harvest, inventory
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC as V
    from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
    s = harvest._session(a.row); x, _ = harvest.e01_inputs(inventory.member(a.row.split(".")[0])); n = a.images or len(x); r = pickle.load(open(Path(s["working_directory"]) / "Soft Core Mapping.ir_graph_unbounded.pickle", "rb"))
    if r.get("ir") is None: raise SystemExit(f"REFUSED: no mapping without core limits: {r.get('note')}")
    p = build_identity_hybrid_mapping(ir_graph=r["ir"]); flow = ValueHybridCoreFlow(p, device=V.device, dtype=V.core_dtype); parts = common.ROWS / a.row / "parts"; parts.mkdir(exist_ok=True); t = time.time()
    for old in parts.glob("ref_fp64_*.npy"): old.unlink()
    def run(lo):
        hi = min(n, lo + 125)
        with torch.no_grad(): np.save(parts / f"ref_fp64_{lo:05d}_{hi:05d}.npy", flow(x[lo:hi].to(V.input_dtype)).double().numpy())
    forked(list(range(0, n, 125)), a.procs, run); print(json.dumps({"images": n, "s": round(time.time() - t, 1), "stages": len(p.stages), "peak_rss_kb": common.peak_rss_kb()}), flush=True); return 0


def merge(a):
    state = tree_state(); params = setup(a.row); import harvest, lean; own = harvest.load_mapping; harvest.load_mapping = lambda ses: shared(types.SimpleNamespace(load_mapping=own), lean, ses)
    if a.images:
        if ROOT == RECORD: raise SystemExit("REFUSED: a run of record reads all images")
        whole = harvest.e01_inputs; harvest.e01_inputs = lambda *q: tuple(v[: a.images] for v in whole(*q))
    rc = harvest.merge(a.row, a.golden)
    if rc: return rc
    import collect_row
    return collect_row.collect(a.row, params, state, record=ROOT == RECORD, images=a.images, golden=a.golden)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("prepare", "build", "outputs", "ref", "merge")); ap.add_argument("--row", required=True); ap.add_argument("--images", type=int, default=None); ap.add_argument("--golden", type=int, default=512); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args(); return globals()[a.cmd](a)


if __name__ == "__main__": sys.exit(main())
