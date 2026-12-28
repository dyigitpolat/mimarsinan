""
from __future__ import annotations

import argparse, functools, hashlib, json, os, shutil, sys, time
from pathlib import Path

W = Path("records/revision/multiplier_width")
S4 = Path("records/revision/multiplier_width_24_bits")
TREE = Path(os.environ.get("WT", "/work/worktrees/rw-pyramid"))
COMMIT = os.environ.get("WT_COMMIT", "d8c72cbb")
MULT_BITS = 32
E2E = Path("records/e2e")
DRIVER = E2E / "driver"
ROWS_R20 = E2E / "routeb" / "rows_r20"
CORES = {"B0": None, "W05": 30, "B1": 43930, "B2": 10983}
KEYS = {f"S4.T-INT.b.{b}.256x256": b for b in CORES}
FROM = {"B1": "B0", "B2": "B0"}
NEW, PASS_BUDGET = ("W05",), 65536
FIRST, START = ("Model Configuration", "Model Building"), "Soft Core Mapping"


def cores_of(key: str) -> int:
    n = CORES[KEYS[key]]
    return int(n) if n is not None else int(json.loads((W / "plan" / "full.json").read_text())["M"])


def setup(key: str):
    if key not in KEYS:
        raise SystemExit(f"REFUSED: {key} is no row of this campaign")
    if os.environ.get("E2E_ROWS_ROOT") not in (str(W / "rows"), str(W / "smoke" / "rows")):
        raise SystemExit("REFUSED: E2E_ROWS_ROOT must be this campaign's rows or smoke/rows")
    os.environ["E2E_FOOTPRINT_ROOT"] = str(ROWS_R20)
    sys.path.insert(0, str(DRIVER))
    import mimarsinan
    if Path(mimarsinan.__file__).resolve().parents[2] != TREE:
        raise SystemExit(f"REFUSED: mimarsinan from {mimarsinan.__file__}")
    import common, declarations, configs
    tree = common.toolchain_provenance()
    if not tree["commit"].startswith(COMMIT) or tree["dirty"]:
        raise SystemExit(f"REFUSED: the tree is at {tree['commit']}, dirty {tree['dirty']}")
    declarations.FAMILIES = {k: (*v, *NEW) for k, v in declarations.FAMILIES.items()}
    declarations.SCHEDULED = (*declarations.SCHEDULED, *NEW)
    declarations.budget_count = lambda b, f, m: cores_of(key)
    make0 = declarations.make_config
    declarations.make_config = lambda row, **kw: plan_document(make0(row, **kw), row)
    return configs


def plan_document(cfg: dict, row) -> dict:
    pc, dp = cfg["platform_constraints"], cfg["deployment_parameters"]
    pc["readout_law"]["mult_bits"] = MULT_BITS
    dp["host_kernel_evaluation"] = "per_sample"
    dp["deployment_metric_full_eval"] = False
    note = f"PyramidNet-110 with every trained grid placed, {MULT_BITS}-bit multipliers: {row.budget}, on-chip bias"
    pc["target_overrides"]["cores"]["note"] = note
    if row.budget == "W05":
        pc["max_schedule_passes"], pc["position_multiplexing"] = PASS_BUDGET, True
        pc["pipelined_multiplexing"], pc["reduction_core_banks"] = True, True
        pc["target_overrides"]["cores"]["note"] = note + ", one stored copy of each kernel"
    return cfg


def trained_map():
    ""
    import quantizer_map, torch
    from mimarsinan.mapping.support.trained_state import TrainedGrid, trained_state_document

    def cnn_document(model, lanes, platform, *, source):
        graph = torch.fx.symbolic_trace(model).graph
        inputs = quantizer_map.input_lanes(model)
        trained = {n: TrainedGrid(float(g["theta"]), float(g.get("shift") or 0.0), bool(g.get("signed")),
                                  "floor" if n in inputs else None) for n, g in lanes.items()}
        flow = quantizer_map._convert(model, (3, 32, 32), 100, platform)
        return trained_state_document(flow.get_mapper_repr(), graph, trained, platform, source=source)
    quantizer_map.cnn_document = cnn_document


def digester():
    sys.path.insert(0, str(TREE / "tests" / "identity"))
    import identity_digests as ID
    sys.path.pop(0)
    return ID


def record_plans(out: Path):
    from mimarsinan.mapping.support.schedule import pass_planner as PP
    ID = digester()
    calls, original = [], PP.plan_segment_passes

    def planned(*a, **k):
        t = time.time(); plan = original(*a, **k); t1 = time.time()
        calls.append({"plan_sha256": ID.digest(plan, ID.WALL_KEYS), "feasible": bool(getattr(plan, "feasible", True)),
                      "passes": len(getattr(plan, "pass_lists", None) or ()), "plan_s": round(t1 - t, 2)})
        (out / "plan_calls.json").write_text(json.dumps(calls, indent=1))
        return plan
    for module in list(sys.modules.values()):
        if getattr(module, "plan_segment_passes", None) is original:
            setattr(module, "plan_segment_passes", planned)


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


def run_from_fused(session, key: str, out: Path, stop=None):
    ""
    import harvest, run_row
    from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache
    from mimarsinan.pipelining.core.engine import pipeline_resume
    b0 = key.replace(f".{KEYS[key]}.", ".B0.")
    a, b = (json.loads(p.read_text())["platform_constraints"]["quantizer_state"]["sha256"] for p in (out / "config.json", S4 / "rows" / b0 / "config.json"))
    if a != b:
        raise SystemExit(f"REFUSED: the maps of {key} and {b0} differ: {a} and {b}")
    src = next((S4 / "runs" / b0).glob("*_deployment_run"))
    pipe = session.pipeline
    session.surface_config_advisories()
    pipe.run(stop_step=FIRST[-1])
    work = Path(pipe.working_directory); names = [n for n, _ in pipe.steps]; before = names[len(FIRST):names.index(START)]
    meta, mine, copied = json.loads((src / "metadata.json").read_text()), json.loads((work / "metadata.json").read_text()), {}
    need = run_row.split_need(pipe, START, pipeline_resume)
    for entry, (strategy, filename) in meta.items():
        if entry.split(".", 1)[0] in before or entry.startswith("__"):
            p = Path(PipelineCache.LOAD_STORE_STRATEGIES[strategy](filename).path(str(src)))
            shutil.copy2(p, work / p.name)
            if entry in need or entry.startswith("__"): mine[entry] = [strategy, filename]
            copied[entry] = sha(p)
    for extra in ("retention_ledger.json",):
        if (src / extra).is_file(): shutil.copy2(src / extra, work / extra); copied[extra] = sha(src / extra)
    (work / "metadata.json").write_text(json.dumps(mine)); pipe.load_cache()
    net = harvest.tuned_network(work)
    (out / "fused_start.json").write_text(json.dumps({"source_run": str(src), "map_sha256": a, "network": net, "copied": copied, "needed": need}, indent=1))
    if pipe.get_resolved_start_step(START) != START:
        raise SystemExit("REFUSED: the recorded entries do not feed a start at Soft Core Mapping")
    pipe.run_from(START, stop_step=stop)


def resumed(session, out: Path):
    ""
    pipe = session.pipeline; pipe.load_cache()
    done = {e.split(".", 1)[0] for e in json.loads((Path(pipe.working_directory) / "metadata.json").read_text()) if not e.startswith("__")}
    names = [n for n, _ in pipe.steps]; start = next(n for n in names if n not in done and n not in ("Quantization Verification", "Core Quantization Verification"))
    start = {"Soft Core Mapping": "Soft Core Mapping"}.get(start, start); got = pipe.get_resolved_start_step(start)
    (out / "resumed.json").write_text(json.dumps({"done": sorted(done), "start": start, "resolved": got, "t": time.strftime("%F %T")}, indent=1))
    print(f"[pyr_row] resumed at {got} (asked {start})"); session.surface_config_advisories(); pipe.run_from(got)


def session(a) -> int:
    configs = setup(a.row)
    import torch
    torch.set_num_threads(a.threads)
    import common, e01_provider, run_row
    trained_map()
    run_row.footprint_of = lambda row: (cores_of(a.row), {"plan": "shape-only plan of this tree (scripts/plan_probe.py)" if row.budget == "B0" else "declared count"})
    row = configs.make_row(*a.row.split("."))
    out = common.ROWS / row.key
    from mimarsinan.pipelining.session import PipelineSession
    import mimarsinan.pipelining.pipeline_steps.mapping.hard_core_mapping_step
    out.mkdir(parents=True, exist_ok=True)
    record_plans(out)
    from0 = PipelineSession.from_config
    old = None
    if a.resume:
        old = out / f"stopped_{int(time.time())}"; old.mkdir()
        for n in ("session.json", "config.json", "pipeline_stdout.log"):
            if (out / n).exists(): (out / n).rename(old / n)

    def from_config(*args, **kw):
        s = from0(*args, **kw)
        if a.stop and not a.fused: s.run = lambda: (s.surface_config_advisories(), s.pipeline.run(stop_step=a.stop))
        elif a.resume: s.run = functools.partial(resumed, s, out)
        elif row.budget in FROM or a.fused: s.run = functools.partial(run_from_fused, s, row.key, out, a.stop)
        return s
    PipelineSession.from_config = from_config
    t0 = time.time()
    runs = W / ("smoke/runs" if a.smoke else "runs")
    rec = run_row.run(row, runs, None, None, *((e01_provider.SMOKE_PROVIDER_NAME,) if a.smoke else ()))
    print(json.dumps({k: rec.get(k) for k in ("row", "status", "error", "steps_run", "wall_s", "peak_rss_kb")}, indent=1, default=str)[:4000])
    print("wall", round(time.time() - t0, 1), flush=True)
    return 0 if rec.get("status") == "ran" else 1


def config(a) -> int:
    ""
    configs = setup(a.row)
    import common, loader, inventory, run_row
    trained_map()
    if KEYS[a.row] == "B0" and not (W / "plan" / "full.json").exists(): CORES["B0"] = 200000
    row = configs.make_row(*a.row.split(".")); member = inventory.member(row.member)
    out = W / "plan" / row.key; out.mkdir(parents=True, exist_ok=True)
    model, split, _ = loader.load_checkpoint(member, configs.checkpoint_of(row))
    draft = configs.make_config(row, footprint=1, weight_source=out / "w.pt", generated_root=out, parity_samples=None)
    state, report = run_row.write_state_map(row, out, model, split, draft)
    common.atomic_write_json(out / "lane_state.json", split.lanes)
    print(json.dumps({**state, "trained_grids": len(split.lanes), **{k: v for k, v in report.items() if k != "platform_fragment"}}, default=str))
    common.atomic_write_json(out / "config.json", configs.make_config(row, footprint=1, weight_source=out / "w.pt", generated_root=out, parity_samples=None, quantizer_state=state))
    return 0


def shard(a) -> int:
    ""
    import inspect
    setup(a.row)
    import harvest
    text = inspect.getsource(harvest.shard); old = "torch.cat([flow(x[i: min(i + 8, hi)].to(dtype)).double() for i in range(lo, hi, 8)])"
    if text.count(old) != 1:
        raise SystemExit("REFUSED: harvest.shard no longer holds its loop of eight images")
    exec(compile(text.replace(old, old.replace("i + 8", f"i + {a.batch}").replace("hi, 8)", f"hi, {a.batch})")), harvest.__file__, "exec"), harvest.__dict__)
    done = Path(os.environ["E2E_ROWS_ROOT"]) / a.row / "parts" / f"shard_{a.lo:05d}_{a.hi:05d}.json"
    if done.exists():
        print("already there:", done); return 0
    return harvest.shard(a.row, a.lo, a.hi, a.glo, a.ghi)


def merge(a) -> int:
    setup(a.row)
    import harvest
    return harvest.merge(a.row, a.golden)


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("session"); s.add_argument("--row", required=True); s.add_argument("--stop", default=None); s.add_argument("--threads", type=int, default=1)
    s.add_argument("--smoke", action="store_true"); s.add_argument("--fused", action="store_true"); s.add_argument("--resume", action="store_true")
    c = sub.add_parser("config"); c.add_argument("--row", required=True)
    h = sub.add_parser("shard"); h.add_argument("--row", required=True)
    for n in ("--lo", "--hi"): h.add_argument(n, type=int, required=True)
    for n in ("--glo", "--ghi"): h.add_argument(n, type=int, default=0)
    h.add_argument("--batch", type=int, default=40)
    m = sub.add_parser("merge"); m.add_argument("--row", required=True); m.add_argument("--golden", type=int, default=512)
    a = ap.parse_args()
    return {"session": session, "config": config, "shard": shard, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
