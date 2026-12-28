""
from __future__ import annotations
import argparse, copy, json, os, subprocess, sys, time, types
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from nets import *
E2E = Path("records/e2e"); DRIVER = E2E / "driver"
WT, ROOT = Path(os.environ["WT"]).resolve(), Path(os.environ["ROOT"]).resolve()
COMMIT = "0ed6a3907ed0a0133870fe251fc02768fea5ea16"
CHANNELS = H / "e2e_members_channels.py"; CHANNELS_SHA = "3f1e478797961102c158555acf6161a812b21b2ab33437496cdb07d0f3ca5c68"
RECORD = (B3 / "out/run").resolve()
QUICK = {"deployment_metric_full_eval": False, "value_parity_samples": 64}


def tree_state():
    git = lambda *a: subprocess.run(["git", "--no-optional-locks", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    s = {"tree": str(WT), "commit": git("rev-parse", "HEAD"), "tags": git("tag", "--points-at", "HEAD").split(), "changed_files": git("status", "--porcelain", "--untracked-files=no").splitlines()}
    s["frozen"] = s["commit"] == COMMIT and "tcad-rework-freeze-rc3" in s["tags"] and not s["changed_files"]
    if ROOT == RECORD and not s["frozen"]:
        raise SystemExit(f"REFUSED: a run of record needs the tag tcad-rework-freeze-rc3 at {COMMIT} and an unchanged tree: {s}")
    return s


def setup(key, quick=False):
    if key not in KEYS:
        raise SystemExit(f"REFUSED: {key} is no deployment of package B3")
    if ROOT == RECORD and quick:
        raise SystemExit("REFUSED: a run of record is not quick")
    if os.environ.get("E2E_ROWS_ROOT") != str(ROOT / "rows"):
        raise SystemExit(f"REFUSED: E2E_ROWS_ROOT must be {ROOT / 'rows'}")
    if sha(CHANNELS) != CHANNELS_SHA:
        raise SystemExit("REFUSED: the patched member builder changed")
    import torch
    torch.set_num_threads(1)
    import mimarsinan
    if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
        raise SystemExit(f"REFUSED: mimarsinan from {mimarsinan.__file__}")
    sys.path.insert(0, str(DRIVER))
    import common
    m = types.ModuleType("e2e_members"); m.__file__ = str(DRIVER / "members/e2e_members.py"); sys.modules["e2e_members"] = m
    exec(compile(CHANNELS.read_text(), str(CHANNELS), "exec"), m.__dict__)
    import inventory, declarations, configs, harvest
    from mimarsinan.mapping.lanes.declaration import lanes_executed
    params = {}
    for k, (tag, seed) in KEYS.items():
        if k != key: continue
        name, prefix, budget = NETS[tag][:3]; doc, path, digest, man = document(tag, seed); f, s, dev, rec = checkpoint(tag, seed)
        cfg = doc["deployment_parameters"]["model_config"]; n = sum(p.numel() for p in m.build_x10ta(cfg["depth"], float(cfg.get("width", 1.0)), 100, cfg.get("channels")).parameters())
        want = int(json.loads(rec.read_text())["params"])
        if n != want: raise SystemExit(f"REFUSED: {key} builds {n} parameters, the training record states {want}")
        inventory.MEMBERS[f"{prefix}s{seed}"] = inventory.Member(f"{prefix}s{seed}", f"{name} seed {seed}", "e2e_x10ta_resnet", dict(cfg), n, inventory.CNN_NORMALIZATION, None,
                                                                 {"qat": inventory.Checkpoint(str(f), s, dev, "qat", "filling_networks, 28 December")})
        params = dict(tag=tag, seed=seed, network=name, document=str(path), document_sha256=digest, manifest=man, doc=doc, checkpoint=str(f), checkpoint_sha256=s, training_count=dev)
    b = params["manifest"]["row"].split(".")[3]; member = key.split(".")[0]; table = {member: ("256x64", 169, "plan n169_1 of dram_interface", ("B0", b))}
    declarations.DESIGN_BUDGETS = (*declarations.DESIGN_BUDGETS, b); declarations.SCHEDULED = (*declarations.SCHEDULED, b); declarations.MULTIPLEXED = (*declarations.MULTIPLEXED, b)
    declarations.DESIGN_TABLES = {**declarations.DESIGN_TABLES, b: table}; declarations.DESIGN_SOURCES = {**declarations.DESIGN_SOURCES, b: "exploration"}
    declarations.FAMILIES = {**declarations.FAMILIES, ("T-INT", "b"): (*declarations.FAMILIES[("T-INT", "b")], b)}
    own = declarations.make_config

    def make_config(row, *, footprint=None, weight_source=None, generated_root=None, quantizer_state=None, parity_samples=None, provider=None, **kw):
        d = copy.deepcopy(params["doc"]); d["deployment_parameters"]["weight_source"] = str(weight_source); d["generated_files_path"] = str(generated_root)
        if d["experiment_name"] != row.key.replace(".", "__"): raise SystemExit(f"REFUSED: the plan document names {d['experiment_name']}")
        if quantizer_state is None: d["platform_constraints"].pop("quantizer_state")
        else: d["platform_constraints"]["quantizer_state"] = {"file": str(quantizer_state["file"]), "sha256": str(quantizer_state["sha256"])}
        if quick: d["deployment_parameters"].update(QUICK)
        return d
    declarations.make_config = make_config
    harvest._design = lambda row, census: None

    import quantizer_map
    def cnn_document(model, lanes, platform, *, source):
        from mimarsinan.mapping.support.trained_state import TrainedGrid, trained_state_document
        if lanes_executed(platform) is None: raise SystemExit("REFUSED: the plan document executes no lanes")
        graph = torch.fx.symbolic_trace(model).graph; inputs = quantizer_map.input_lanes(model)
        trained = {n: TrainedGrid(float(g["theta"]), float(g.get("shift") or 0.0), bool(g.get("signed")), "floor" if n in inputs else None) for n, g in lanes.items()}
        return trained_state_document(quantizer_map._convert(model, (3, 32, 32), 100, platform).get_mapper_repr(), graph, trained, platform, source=source)
    import torch.fx
    quantizer_map.cnn_document = cnn_document
    return params, own


def session(a):
    state = tree_state(); params, own = setup(a.row, a.quick)
    import common, configs, declarations, run_row
    row = configs.make_row(*a.row.split(".")); out = common.ROWS / row.key; out.mkdir(parents=True, exist_ok=True)
    mine = declarations.make_config(row, weight_source="w", generated_root="g", quantizer_state={"file": "f", "sha256": "s"})
    theirs = own(row, footprint=None, weight_source="w", generated_root="g", quantizer_state={"file": "f", "sha256": "s"}, parity_samples=None)
    diff = {s: sorted(k for k in set(mine[s]) | set(theirs[s]) if mine[s].get(k) != theirs[s].get(k)) for s in ("platform_constraints", "deployment_parameters")}
    info = {k: v for k, v in params.items() if k != "doc"} | {"record": ROOT == RECORD, "quick": a.quick, "tree": state, "keys_of_the_plan_document_beyond_the_drivers_own_form": diff, "scripts": {p.name: sha(p) for p in sorted(H.glob("*.py"))}}
    common.atomic_write_json(out / "plan.json", info); print(json.dumps({k: info[k] for k in ("row",) if k in info} | {"differs": diff}), flush=True)
    t = time.time(); rec = run_row.run(row, ROOT / "runs", None, None)
    print(json.dumps({k: rec.get(k) for k in ("row", "status", "error", "steps_run", "wall_s", "peak_rss_kb")}, indent=1, default=str)[:4000]); print("wall", round(time.time() - t, 1), flush=True)
    return 0 if rec.get("status") == "ran" else 1


def shard(a):
    tree_state(); setup(a.row, a.quick); import harvest
    return harvest.shard(a.row, a.lo, a.hi, a.glo, a.ghi)


def identity_program(work):
    ""
    import pickle
    from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
    with open(Path(work) / "Soft Core Mapping.ir_graph_unbounded.pickle", "rb") as f: r = pickle.load(f)
    if r.get("ir") is None: raise SystemExit(f"REFUSED: no mapping without core limits: {r.get('note')}")
    return build_identity_hybrid_mapping(ir_graph=r["ir"])


def ref(a):
    tree_state(); setup(a.row, a.quick)
    import numpy as np, torch, common, harvest, inventory
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC as V
    s = harvest._session(a.row); x, _ = harvest.e01_inputs(inventory.member(a.row.split(".")[0])); hi = min(a.hi, len(x))
    program = identity_program(s["working_directory"]); flow = ValueHybridCoreFlow(program, device=V.device, dtype=V.core_dtype); parts = common.ROWS / a.row / "parts"; parts.mkdir(exist_ok=True)
    t = time.time()
    with torch.no_grad(): out = torch.cat([flow(x[i: min(i + 64, hi)].to(V.input_dtype)).double() for i in range(a.lo, hi, 64)]).numpy()
    np.save(parts / f"ref_fp64_{a.lo:05d}_{hi:05d}.npy", out); print(json.dumps({"lo": a.lo, "hi": hi, "s": round(time.time() - t, 1), "stages": len(program.stages), "cores": sum(len(q.hard_core_mapping.cores) for q in program.stages if q.kind == "neural"), "peak_rss_kb": common.peak_rss_kb()}), flush=True)
    return 0


def merge(a):
    state = tree_state(); params, _ = setup(a.row, a.quick)
    import harvest
    if a.images is not None:
        if ROOT == RECORD: raise SystemExit("REFUSED: a run of record reads all images")
        whole = harvest.e01_inputs; harvest.e01_inputs = lambda *q: tuple(v[: a.images] for v in whole(*q))
    rc = harvest.merge(a.row, a.golden)
    if rc: return rc
    import collect_row
    return collect_row.collect(a.row, params, state, record=ROOT == RECORD, images=a.images, golden=a.golden)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("session", session), ("shard", shard), ("ref", ref), ("merge", merge)):
        s = sub.add_parser(n); s.add_argument("--row", required=True); s.add_argument("--quick", action="store_true"); s.set_defaults(f=f)
        if n in ("shard", "ref"): s.add_argument("--lo", type=int, required=True); s.add_argument("--hi", type=int, required=True)
        if n == "shard": s.add_argument("--glo", type=int, default=0); s.add_argument("--ghi", type=int, default=0)
        if n == "merge": s.add_argument("--golden", type=int, default=512); s.add_argument("--images", type=int, default=None)
    a = ap.parse_args(); return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
