""
from __future__ import annotations

import argparse, contextlib, copy, functools, hashlib, importlib, json, os, shutil, sys, time
from pathlib import Path

W = Path(os.environ["D"]).resolve() / "c_rows"
WT = Path(os.environ["WT"]).resolve()
E2E = Path("records/e2e")
DRIVER = E2E / "driver"
ROWS_R20, ROWS_AT = E2E / "routeb" / "rows_r20", E2E / "tlif_tuned" / "rows_r20"
TUNED = Path("/scratch/tcad/cut/tread_lock/programs")
CORES = {
    "C1.T-INT.b.W05.128x256": 172, "C1.T-INT.b.W05.512x256": 43,
    "C1.T-INT.b.W1.256x256": 205, "C1.T-INT.b.W05.256x256": 86, "C2.T-INT.b.W05.256x256": 43, "C3.T-INT.b.W05.256x256": 22,
    "C4.T-INT.b.W05.256x256": 12, "C5.T-INT.b.W05.256x256": 5, "R10w100.T-INT.b.W05.256x256": 40,
    "R10w050.T-INT.b.W05.256x256": 10, "S1.T-INT.b.W05.256x256": 6, "S4.T-INT.b.W05.256x256": 30,
    "ViT.T-VAL8-INT.b.W05.256x256": 29, "ViT.T-VAL8-OP.b-op.W05.256x256": 29,
    "C5.T-LIF.a.W05.256x256": 6, "C5.T-LIF.at.W05.256x256": 6, "C1.T-LIF.at.W05.256x256": 86,
    "C5.T-LIF.a.W05c.256x256": 5, "C5.T-LIF.at.W05c.256x256": 5, "C1.T-LIF.at.W05c.256x256": 36, "C1.T-LIF.a.W05c.256x256": 36,
    "S4.T-INT.b.B0.256x256": None,
}
NEW = ("W05", "W05c", "W1")
PER_SAMPLE_MEMBERS = ("S1", "S4", "ViT")
PASS_BUDGET = 65536


RECORDED = {**{k: Path("records/revision/half_weights/runs/C1.T-INT.b.W05.256x256") for k in ("C1.T-INT.b.W05.128x256", "C1.T-INT.b.W05.512x256")}, "S1.T-INT.b.W05.256x256": Path("/scratch/tcad/routeb_runs_r20/S1.T-INT.b.B1.256x256")}
NOTE = "early runs of the rework (CAP-2): one stored copy of each kernel, "


def cores_of(key: str) -> int:
    n = CORES[key]
    if n is None:
        n = json.loads((W / "plan" / "s4_full.json").read_text())["M"]
    return int(n)


def setup(key: str):
    member, target, route, budget, geometry = key.split(".")
    if key not in CORES:
        raise SystemExit(f"REFUSED: {key} is no early row")
    want = W / "rows"
    if os.environ.get("E2E_ROWS_ROOT") != str(want):
        raise SystemExit(f"REFUSED: E2E_ROWS_ROOT must be {want}")
    os.environ["E2E_FOOTPRINT_ROOT"] = str(ROWS_AT if route == "at" else ROWS_R20)
    if route == "at":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(DRIVER))
    import mimarsinan
    if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
        raise SystemExit(f"REFUSED: mimarsinan from {mimarsinan.__file__}")
    import declarations, configs
    declarations.GEOMETRIES.update({"128x256": (128, 256), "512x256": (512, 256)})
    check0 = declarations.check_row
    declarations.check_row = lambda m, t, r, b, g: check0(m, t, r, b, "256x256" if g in ("128x256", "512x256") and key in CORES else g)
    declarations.FAMILIES = {k: (*v, *NEW) for k, v in declarations.FAMILIES.items()}
    declarations.SCHEDULED = (*declarations.SCHEDULED, *NEW)
    count0 = declarations.budget_count
    declarations.budget_count = lambda b, f, m: cores_of(key) if (b in NEW or key.endswith(".B0.256x256")) else count0(b, f, m)
    if target == "T-LIF":
        import lif_memo
        lif_memo.install()
        import mimarsinan.pipelining.pipeline_steps.mapping.hard_core_mapping_step as HS
        check = HS.run_static_program_check
        def unpatched(*a, **k):
            with lif_memo.paused(): return check(*a, **k)
        HS.run_static_program_check = unpatched
    make0 = declarations.make_config
    declarations.make_config = lambda row, **kw: plan_document(make0(row, **kw), row)
    return configs


def plan_document(cfg: dict, row) -> dict:
    ""
    pc, dp = cfg["platform_constraints"], cfg["deployment_parameters"]
    if row.member in PER_SAMPLE_MEMBERS:
        dp["host_kernel_evaluation"] = "per_sample"
    if row.member in ("S1", "S4"):
        dp["deployment_metric_full_eval"] = False
    if row.budget not in NEW:
        return cfg
    lif = row.target == "T-LIF"
    pc["max_schedule_passes"], pc["position_multiplexing"] = PASS_BUDGET, True
    if lif:
        dp["deployment_metric_full_eval"] = False
        if row.member == "C1": dp["spike_count_parity_samples"] = 128
        dp["lif_depth_balancing_relays"] = False
    else:
        pc["pipelined_multiplexing"] = True
        pc["target_overrides"]["cores"]["note"] = NOTE + f"{row.budget}, on-chip bias"
    if row.geometry in ("128x256", "512x256"): dp["value_parity_samples"] = 64
    if row.target == "T-INT":
        pc["reduction_core_banks"] = True
    return cfg


def trained_map(run_row):
    ""
    import quantizer_map, torch
    from mimarsinan.mapping.lanes.declaration import lanes_executed
    from mimarsinan.mapping.support.trained_state import TrainedGrid, trained_state_document
    driver_document = quantizer_map.cnn_document

    def cnn_document(model, lanes, platform, *, source):
        if lanes_executed(platform) is None:
            return driver_document(model, lanes, platform, source=source)
        graph = torch.fx.symbolic_trace(model).graph
        inputs = quantizer_map.input_lanes(model)
        trained = {n: TrainedGrid(float(g["theta"]), float(g.get("shift") or 0.0), bool(g.get("signed")),
                                  "floor" if n in inputs else None) for n, g in lanes.items()}
        flow = quantizer_map._convert(model, (3, 32, 32), 100, platform)
        return trained_state_document(flow.get_mapper_repr(), graph, trained, platform, source=source)
    quantizer_map.cnn_document = cnn_document


def digester():
    sys.path.insert(0, str(WT / "tests" / "identity"))
    import identity_digests as ID
    sys.path.pop(0)
    return ID


def record_plans(out: Path):
    ""
    from mimarsinan.mapping.support.schedule import pass_planner as PP
    ID = digester()
    calls, original = [], PP.plan_segment_passes

    def planned(*a, **k):
        t = time.time(); plan = original(*a, **k); t1 = time.time()
        calls.append({"plan_sha256": ID.digest(plan, ID.WALL_KEYS), "feasible": bool(getattr(plan, "feasible", True)),
                      "passes": len(getattr(plan, "pass_lists", None) or ()), "plan_s": round(t1 - t, 2), "digest_s": round(time.time() - t1, 2)})
        (out / "plan_calls.json").write_text(json.dumps(calls, indent=1))
        return plan
    for module in list(sys.modules.values()):
        if getattr(module, "plan_segment_passes", None) is original:
            setattr(module, "plan_segment_passes", planned)


FIRST = ("Model Configuration", "Model Building")
START = "Soft Core Mapping"


def tuned_run(session, key: str, out: Path):
    ""
    import harvest
    from mimarsinan.pipelining.core.engine import pipeline_resume
    import run_row
    b0 = ".".join([*key.split(".")[:3], "B0", key.split(".")[4]])
    src = next((RECORDED.get(key) or TUNED / b0).glob("*_deployment_run"))
    pipe = session.pipeline
    session.surface_config_advisories()
    pipe.run(stop_step=FIRST[-1])
    work = Path(pipe.working_directory)
    names = [n for n, _ in pipe.steps]
    before = names[len(FIRST):names.index(START)]
    meta, mine, copied = json.loads((src / "metadata.json").read_text()), json.loads((work / "metadata.json").read_text()), {}
    from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache
    need = run_row.split_need(pipe, START, pipeline_resume)
    for entry, (strategy, filename) in meta.items():
        if entry.split(".", 1)[0] in before or entry.startswith("__"):
            p = Path(PipelineCache.LOAD_STORE_STRATEGIES[strategy](filename).path(str(src)))
            if not p.is_file():
                copied[entry] = "absent in the recorded run"; continue
            shutil.copy2(p, work / p.name)
            if entry in need or entry.startswith("__"): mine[entry] = [strategy, filename]
            copied[entry] = hashlib.sha256(p.read_bytes()).hexdigest()
    for extra in ("ft_pass_walls.json", "retention_ledger.json"):
        if (src / extra).is_file():
            shutil.copy2(src / extra, work / extra); copied[extra] = hashlib.sha256((src / extra).read_bytes()).hexdigest()
    (work / "metadata.json").write_text(json.dumps(mine))
    pipe.load_cache()
    net = harvest.tuned_network(work)
    want = net["state_sha256"] if key in RECORDED else json.loads((ROWS_AT / b0 / "result.json").read_text())["tuned_network"]["state_sha256"]
    rec = {"source_run": str(src), "row_of_record": str((ROWS_R20 if key in RECORDED else ROWS_AT) / b0), "tuned_network": net, "tuned_network_of_record": want,
           "copied_entries": copied, "needed": need}
    (out / "tuned_start.json").write_text(json.dumps(rec, indent=1))
    if net.get("state_sha256") != want:
        raise SystemExit(f"REFUSED: the recorded network is {net.get('state_sha256')}, the row of record states {want}")
    if pipe.get_resolved_start_step(START) != START:
        raise SystemExit("REFUSED: the recorded entries do not feed a start at Soft Core Mapping")
    pipe.run_from(START)


def second_part(session, key: str, part1: Path, out: Path):
    ""
    pipe, start = session.pipeline, "Hard Core Mapping"
    old, src = json.loads((part1 / "config.json").read_text()), next((part1 / "run").glob("*_deployment_run")); new = json.loads((out / "config.json").read_text())
    differ = sorted(k for s in ("deployment_parameters", "platform_constraints") for k in set(old[s]) | set(new[s]) if old[s].get(k) != new[s].get(k))
    if differ != ["deployment_metric_full_eval"]:
        raise SystemExit(f"REFUSED: the two parts' documents differ at {differ}")
    work = Path(pipe.working_directory); names = [n for n, _ in pipe.steps]; before = names[: names.index(start)]; copied = {}
    for p in sorted(src.iterdir()):
        if p.is_file() and not p.name.startswith("Hard Core Mapping"):
            shutil.copy2(p, work / p.name); copied[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    done = {e.split(".", 1)[0] for e in json.loads((work / "metadata.json").read_text()) if not e.startswith("__")}
    (out / "second_part.json").write_text(json.dumps({"part1": str(part1), "start": start, "steps_before": before, "steps_with_entries": sorted(done), "copied": copied}, indent=1))
    print(f"[early_row] the first part's log ({part1}):"); print((part1 / "pipeline_stdout.log").read_text()); print("[early_row] the second part, from Hard Core Mapping")
    pipe.load_cache()
    if pipe.get_resolved_start_step(start) != start:
        raise SystemExit("REFUSED: the first part's entries do not feed a start at Hard Core Mapping")
    session.surface_config_advisories(); pipe.run_from(start)


def session(a) -> int:
    configs = setup(a.row)
    import torch
    torch.set_num_threads(1)
    import common, run_row
    trained_map(run_row)
    f0 = run_row.footprint_of
    run_row.footprint_of = lambda row: ((cores_of(a.row), {"plan": "shape-only plan of the frozen tree (scripts/plan_probe.py)"})
                                        if row.budget in NEW or row.budget == "B0" else f0(row))
    row = configs.make_row(*a.row.split("."))
    out = common.ROWS / row.key
    from mimarsinan.pipelining.session import PipelineSession
    import mimarsinan.pipelining.pipeline_steps.mapping.hard_core_mapping_step
    out.mkdir(parents=True, exist_ok=True)
    record_plans(out)
    if row.route == "at" or row.key in RECORDED:
        from0 = PipelineSession.from_config

        def from_config(*args, **kw):
            s = from0(*args, **kw)
            s.run = functools.partial(tuned_run, s, row.key, out)
            return s
        PipelineSession.from_config = from_config
    part1 = W / "rows_failed" / f"{row.key}.part1"
    if part1.is_dir():
        from1 = PipelineSession.from_config

        def continued(*args, **kw):
            s = from1(*args, **kw)
            s.run = functools.partial(second_part, s, row.key, part1, out)
            return s
        PipelineSession.from_config = continued
    t0 = time.time()
    rec = run_row.run(row, Path(a.runs), None, None)
    print(json.dumps({k: rec.get(k) for k in ("row", "status", "error", "steps_run", "wall_s", "peak_rss_kb")}, indent=1, default=str)[:4000])
    print("wall", round(time.time() - t0, 1), flush=True)
    return 0 if rec.get("status") == "ran" else 1


def config(a) -> int:
    ""
    configs = setup(a.row)
    import common, loader, inventory, run_row, declarations
    trained_map(run_row)
    row = configs.make_row(*a.row.split(".")); member = inventory.member(row.member)
    out = W / "plan" / row.key; out.mkdir(parents=True, exist_ok=True)
    extra = {}
    if configs.ROUTES[row.route] == "qat":
        model, split, _ = loader.load_checkpoint(member, configs.checkpoint_of(row))
        draft = configs.make_config(row, footprint=1, weight_source=out / "w.pt", generated_root=out, parity_samples=None)
        extra["quantizer_state"], report = run_row.write_state_map(row, out, model, split, draft)
        print(json.dumps({k: v for k, v in report.items() if k != "platform_fragment"}, default=str)[:1500])
    doc = configs.make_config(row, footprint=1, weight_source=out / "w.pt", generated_root=out, parity_samples=None, **extra)
    common.atomic_write_json(out / "config.json", doc)
    return 0


def shard(a) -> int:
    setup(a.row)
    import harvest
    return harvest.shard(a.row, a.lo, a.hi, a.glo, a.ghi)


def merge(a) -> int:
    setup(a.row)
    import harvest
    return harvest.merge(a.row, a.golden)


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("session"); s.add_argument("--row", required=True); s.add_argument("--runs", default=str(W / "runs"))
    c = sub.add_parser("config"); c.add_argument("--row", required=True)
    h = sub.add_parser("shard"); h.add_argument("--row", required=True)
    for n in ("--lo", "--hi"): h.add_argument(n, type=int, required=True)
    for n in ("--glo", "--ghi"): h.add_argument(n, type=int, default=0)
    m = sub.add_parser("merge"); m.add_argument("--row", required=True); m.add_argument("--golden", type=int, default=512)
    a = ap.parse_args()
    return {"session": session, "config": config, "shard": shard, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
