""
import argparse, dataclasses, json, multiprocessing, os, statistics, sys, time, traceback
from collections import Counter
from pathlib import Path

ADMITTED = ("equal", "counterexample", "vacuous")


def _load():
    global torch, R, ex, ARMS, pc, S, SINGLE, program, resolve_spiking_point, ValueHybridCoreFlow, SpikingHybridCoreFlow, VALUE_ARITHMETIC
    global DeployedExecutor, declare, PER_SAMPLE, platform_constraints, ToolchainRefusal
    import torch
    torch.set_num_threads(1)
    from mimarsinan.certification import program_check as pc
    from mimarsinan.certification.program_check.source_run import DeployedExecutor
    from mimarsinan.certification.randomized import executors as ex, program, runner as R
    from mimarsinan.certification.randomized.arms import ARMS, SINGLE_CONDITION_ARMS as SINGLE
    from mimarsinan.certification.randomized.cost_draws import platform_constraints
    from mimarsinan.chip_simulation.spiking_point import resolve_spiking_point
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.common.refusal import ToolchainRefusal
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC
    from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation as declare
    from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow


def deployed_executor(instance, arm):
    ""
    run = ex.RUNS[instance.semantics]
    if run.decode == "value":
        return DeployedExecutor(lambda p: ValueHybridCoreFlow(p, device=VALUE_ARITHMETIC.device, dtype=getattr(torch, arm.value_dtype)))
    point = resolve_spiking_point({**run.config, **({"spike_phase_dither": True} if arm.phase_dither else {})})
    kwargs = {"spike_mode": arm.encoder, **run.flow}
    return DeployedExecutor(lambda p: SpikingHybridCoreFlow((instance.network.input_width,), p, simulation_length=instance.timesteps,
        thresholding_mode="<=", pass_transfer=arm.transfer or run.transfer, phase_dither=arm.phase_dither,
        lif_execution_synchronized=point.integrates_then_emits, soma_law=point.soma_law, spiking_point=point, **kwargs))


def declaration_of(instance, arm, cores, variant=""):
    ""
    run = ex.RUNS[instance.semantics]
    config = {**run.config, "simulation_steps": instance.timesteps, "cycle_accurate_lif_forward": True}
    if arm.phase_dither: config["spike_phase_dither"] = True
    d = pc.declaration_from_config(config, cores=cores, has_laws=run.law is not None)
    if arm.transfer is not None and variant != "declared": d = dataclasses.replace(d, pass_transfer=arm.transfer)
    if d.value: d = dataclasses.replace(d, accumulation={**d.accumulation, "value_census": arm.value_dtype}, upload={"value_census": arm.value_dtype})
    return d


def one(seed, arm_id, control):
    ""
    arm_id, _, variant = arm_id.partition("+")
    arm = ARMS[arm_id].control() if control else ARMS[arm_id]
    out = {"seed": seed, "arm": arm_id, "variant": variant, "control": control}
    with arm.mapped():
        instance = R.instance_for(seed, arm); declared = R.targeted_declaration(seed, arm)
        constraints = platform_constraints(declared, hardware_bias=instance.hardware_bias)
        out.update(semantics=instance.semantics, declaration=json.loads(json.dumps(declared)))
        try: ref = R.reference(instance, arm)
        except R.UNNAMED_FAILURES + (ToolchainRefusal,) as e: return {**out, "outcome": "reference_error", "detail": f"{type(e).__name__}: {e}"[:300]}
        with arm.engaged():
            try: ir, built = R.deployment(instance, constraints, seed, arm)
            except ToolchainRefusal as e: return {**out, "outcome": "refused", "detail": f"{type(e).__name__}: {e}"[:300]}
            except R.UNNAMED_FAILURES as e: return {**out, "outcome": "refused_unnamed", "detail": f"{type(e).__name__}: {e}"[:300]}
            try:
                nodes = R._run(built, instance, arm); windows, mismatches, _ = R.compare(ref.ir, ref.nodes, ir, nodes); golden = 0
                if ex.RUNS[instance.semantics].law is not None:
                    x = ex.input_tensor(instance, torch.float64).numpy()
                    for mapping, held in ((ref.mapping, ref.nodes), (built, nodes)): golden += program.golden_relation(mapping, x, held)[1]
            except R.UNNAMED_FAILURES + (ToolchainRefusal,) as e: return {**out, "outcome": "run_error", "detail": f"{type(e).__name__}: {e}"[:300]}
            out.update(windows=windows, mismatches=mismatches, golden_mismatches=golden, outcome="counterexample" if mismatches or golden else "agree",
                       passes=sum(s.kind == "neural" for s in built.stages))
            declare(ir, PER_SAMPLE); declare(ref.ir, PER_SAMPLE)
            for s in built.stages:
                if s.kind == "compute": s.compute_op.params["host_kernel_evaluation"] = PER_SAMPLE
            t = time.perf_counter()
            try:
                r = pc.check_deployment(built, ir_graph=ir, declaration=declaration_of(instance, arm, constraints["cores"], variant), unbounded_ir=ref.ir,
                                        executor=deployed_executor(instance, arm))
            except Exception as e: return {**out, "check": "did not run", "why": f"{type(e).__name__}: {e}"[:300], "trace": traceback.format_exc()[-1500:]}
            out.update(check="ran", check_s=round(time.perf_counter() - t, 3), strict=r.verified_for_every_input("theorem1"), in_scope=r.in_scope)
    specs = {s.condition: s.theorem for s in r.specs}
    refusal = pc.theorem1_refusal(r)
    out["violated"] = {c: sorted({v.rule for v in r.results[c].violations}) for c in r.violated("theorem1") if specs[c] == "theorem1"}
    out["rejected"] = refusal is not None
    out["first"] = None if refusal is None else refusal.violations[0].text()[:240]
    out["undecided"] = {c: res.status for c, res in r.results.items() if specs[c] == "theorem1" and res.status in ("undecided", "assumed", "not_static")}
    out["undecided_findings"] = {c: sorted({v.rule for v in res.undecided}) for c, res in r.results.items() if res.undecided}
    out["forms"] = len(r.unknown_forms) + len(r.unread_forms)
    return out


def task(t):
    if "torch" not in globals(): _load()
    try: return one(*t)
    except Exception as e: return {"seed": t[0], "arm": t[1], "control": t[2], "outcome": "driver_error", "detail": f"{type(e).__name__}: {e}"[:500], "trace": traceback.format_exc()[-2000:]}


def run(a, rows):
    ""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(a.workers, maxtasksperchild=400) as pool:
        for arm, recorded in rows.items():
            for control in (False, True):
                path = out / f"{arm.replace('/', '_')}{'_control' if control else ''}.jsonl"
                if path.exists(): print("kept", path.name, flush=True); continue
                got = pool.map(task, [(s, arm, control) for s in recorded], chunksize=4)
                for g in got:
                    want = recorded[g["seed"]]
                    if want is None: continue
                    g["recorded"] = want["control"] if control and want.get("control") else (None if control else want["outcome"])
                    if not control:
                        g["as_recorded"] = bool(g["declaration"] == want["declaration"] and g["semantics"] == want["semantics"] and (g.get("windows"), g.get("mismatches"),
                            g.get("golden_mismatches")) == (want["windows"], want["mismatches"], want["golden_mismatches"]))
                    elif g["recorded"]:
                        g["as_recorded"] = {"agree": "equal"}.get(g["outcome"], g["outcome"]) == g["recorded"]
                tmp = path.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(g, sort_keys=True) + "\n" for g in got)); tmp.rename(path)
                print(f"{path.name}: {len(got)} in {time.time() - t0:.0f} s", dict(Counter(g["outcome"] for g in got)), flush=True)


def table(a):
    out = Path(a.out); doc = {}
    for path in sorted(out.glob("only_*.jsonl")):
        if path.stem.endswith("_control"): continue
        rows = [json.loads(l) for l in path.open()]; controls = [json.loads(l) for l in path.with_name(path.stem + "_control.jsonl").open()]
        differ = [r for r in rows if r["outcome"] == "counterexample"]; agree = [r for r in rows if r["outcome"] == "agree"]; seeds = {r["seed"] for r in differ}
        built = [c for c in controls if c.get("check")]; paired = [c for c in built if c["seed"] in seeds]
        hit = lambda rs: sum(r.get("rejected", False) for r in rs)
        openly = lambda rs: sum((not r.get("rejected")) and bool(r.get("undecided") or r.get("undecided_findings") or r.get("forms") or r["check"] != "ran") for r in rs)
        doc[path.stem[5:]] = {
            "accepted": len(rows), "as_recorded": sum(bool(r.get("as_recorded")) for r in rows), "differ": len(differ), "differ_flagged": hit(differ), "differ_open_only": openly(differ),
            "agree": len(agree), "agree_flagged": hit(agree), "agree_open_only": openly(agree), "check_did_not_run": sum(r.get("check") != "ran" for r in rows),
            "controls_built": len(built), "controls_refused": sum(c["outcome"] == "refused" for c in controls), "controls_other": dict(Counter(c["outcome"] for c in controls if not c.get("check") and c["outcome"] != "refused")),
            "controls_differ": sum(c["outcome"] == "counterexample" for c in built), "controls_flagged": hit(built), "controls_strict": sum(bool(c.get("strict")) for c in built), "controls_open_only": openly(built),
            "paired_built": len(paired), "paired_flagged": hit(paired), "paired_as_recorded": sum(bool(c.get("as_recorded")) for c in controls if c["seed"] in seeds),
            "differ_not_flagged": [r["seed"] for r in differ if not r.get("rejected")][:50],
            "agree_not_flagged_strict": sum(bool(r.get("strict")) for r in agree), "differ_strict": sum(bool(r.get("strict")) for r in differ),
            "semantics_accepted": dict(Counter(r["semantics"] for r in rows)), "semantics_differ": dict(Counter(r["semantics"] for r in differ)),
            "semantics_flagged": dict(Counter(r["semantics"] for r in rows if r.get("rejected"))),
            "conditions": dict(Counter(f"{c} {rule}" for r in rows for c, rules in r.get("violated", {}).items() for rule in (rules or ["(derived)"]))),
            "conditions_differ": dict(Counter(c for r in differ for c in r.get("violated", {}))),
            "open_conditions": dict(Counter(f"{c} {s}" for r in rows if not r.get("rejected") for c, s in r.get("undecided", {}).items())),
            "check_s_median": statistics.median([r["check_s"] for r in rows if "check_s" in r] or [0]),
            "outcomes": dict(Counter(r["outcome"] for r in rows))}
    keys = ("accepted", "as_recorded", "differ", "differ_flagged", "differ_open_only", "differ_strict", "agree", "agree_flagged", "agree_open_only", "controls_built", "controls_refused", "controls_differ", "controls_flagged", "controls_strict", "paired_built", "paired_flagged", "check_did_not_run")
    doc["all"] = {k: sum(d[k] for name, d in doc.items() if "+" not in name) for k in keys}
    (out / "table.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(f"{'':12}" + " ".join(f"{k[:14]:>14}" for k in keys))
    for name, d in doc.items(): print(f"{name:12}" + " ".join(f"{d[k]:>14}" for k in keys))
    for name, d in doc.items():
        if name != "all": print(name, "|", d["conditions"], "| differ:", d["conditions_differ"], "| open:", d["open_conditions"], "| not flagged:", d["differ_not_flagged"][:5], "| semantics", d["semantics_accepted"], d["semantics_differ"], d["semantics_flagged"], d["controls_other"], d["check_s_median"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--records"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", default=""); ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--target", type=int, default=25); a = ap.parse_args()
    if a.mode == "table": table(a); sys.exit(0)
    sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[0]); _load(); arms = a.arms.split(",") if a.arms else [*SINGLE, "only/H5-collapse+declared"]
    if a.mode == "run":
        rows = {}
        for arm in arms:
            recorded = [json.loads(l) for l in open(Path(a.records) / f"{arm.partition('+')[0].replace('/', '_')}.jsonl")]
            rows[arm] = {r["seed"]: r for r in recorded if r["outcome"] in ADMITTED}
            assert len(rows[arm]) == 1000, (arm, len(rows[arm]))
    else:
        rows = {arm: {s: None for s in range(a.seed0, a.seed0 + a.target)} for arm in arms}
    run(a, rows)
