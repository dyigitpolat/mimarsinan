""
import argparse, json, multiprocessing, statistics, sys, time, traceback
from collections import Counter
from pathlib import Path


def load():
    global torch, R, ex, ARMS, EVENT_FAULTS, pc, resolve_spiking_point, SpikingHybridCoreFlow, DeployedExecutor, declare, PER_SAMPLE, platform_constraints
    global ToolchainRefusal, drawn_leak, leaking_config, SomaLawRefusalError
    import torch
    torch.set_num_threads(1)
    from mimarsinan.certification import program_check as pc
    from mimarsinan.certification.program_check.source_run import DeployedExecutor
    from mimarsinan.certification.randomized import executors as ex, runner as R
    from mimarsinan.certification.randomized.arms import ARMS, EVENT_FAULTS
    from mimarsinan.certification.randomized.cost_draws import platform_constraints
    from mimarsinan.certification.randomized.leaking.declared import drawn_leak, leaking_config
    from mimarsinan.chip_simulation.spiking_point import resolve_spiking_point
    from mimarsinan.common.refusal import ToolchainRefusal
    from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation as declare
    from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow


def executor(instance, leak):
    ""
    run = ex.RUNS[instance.semantics]; point = resolve_spiking_point(leaking_config(run.config, leak))
    return DeployedExecutor(lambda p: SpikingHybridCoreFlow((instance.network.input_width,), p, simulation_length=instance.timesteps, thresholding_mode="<=",
        pass_transfer=run.transfer, lif_execution_synchronized=point.integrates_then_emits, soma_law=point.soma_law, spiking_point=point, spike_mode="Uniform", **run.flow))


def one(seed, arm_id, control):
    arm = ARMS[arm_id].control() if control else ARMS[arm_id]; out = {"seed": seed, "arm": arm_id, "control": control}
    with arm.mapped():
        instance = R.instance_for(seed, arm); declared = R.targeted_declaration(seed, arm); leak = drawn_leak(arm.leak, R.stratum_seed(seed, arm))
        constraints = platform_constraints(declared, hardware_bias=instance.hardware_bias)
        out.update(semantics=instance.semantics, leak=None if leak is None else [leak.form, leak.amount], T=instance.timesteps)
        try: ref = R.reference(instance, arm, leak)
        except R.UNNAMED_FAILURES + (ToolchainRefusal,) as e: return {**out, "outcome": "reference_error", "detail": f"{type(e).__name__}: {e}"[:300]}
        out["network_mismatches"] = R.network_relation(instance, ref, leak)[2] if control or arm_id not in EVENT_FAULTS else None
        with arm.engaged():
            try:
                ir, built = R.deployment(instance, constraints, seed, arm, leak=leak); executor(instance, leak).flow(built)
            except ToolchainRefusal as e: return {**out, "outcome": "refused", "detail": f"{type(e).__name__}: {e}"[:300]}
            except R.UNNAMED_FAILURES as e: return {**out, "outcome": "refused_unnamed", "detail": f"{type(e).__name__}: {e}"[:300]}
            try: nodes = R._run(built, instance, arm, leak); windows, mismatches, _ = R.compare(ref.ir, ref.nodes, ir, nodes)
            except R.UNNAMED_FAILURES + (ToolchainRefusal,) as e: return {**out, "outcome": "run_error", "detail": f"{type(e).__name__}: {e}"[:300]}
            flat = torch.cat([v.flatten() for v in ex.per_neuron(ref.ir, ref.nodes).values()])
            out.update(windows=windows, mismatches=mismatches, active=float((flat != 0).double().mean()), most_spikes=float(flat.max()), outcome="counterexample" if mismatches else "agree",
                       passes=sum(s.kind == "neural" for s in built.stages), **{k: v for k, v in R.structure(built).items() if k in ("carried", "coresident", "coalesced", "split")})
            declare(ir, PER_SAMPLE); declare(ref.ir, PER_SAMPLE)
            for s in built.stages:
                if s.kind == "compute": s.compute_op.params["host_kernel_evaluation"] = PER_SAMPLE
            config = {**leaking_config(ex.RUNS[instance.semantics].config, leak), "simulation_steps": instance.timesteps, "cycle_accurate_lif_forward": True}
            t = time.perf_counter()
            try: r = pc.check_deployment(built, ir_graph=ir, declaration=pc.declaration_from_config(config, cores=constraints["cores"], has_laws=False), unbounded_ir=ref.ir, executor=executor(instance, leak))
            except Exception as e: return {**out, "check": "did not run", "why": f"{type(e).__name__}: {e}"[:300], "trace": traceback.format_exc()[-1500:]}
            out.update(check="ran", check_s=round(time.perf_counter() - t, 3), strict=r.verified_for_every_input("theorem1"), events_per_step=r.counts.get("events_per_step"))
    specs = {s.condition: s.theorem for s in r.specs}; refusal = pc.theorem1_refusal(r)
    out["violated"] = {c: sorted({v.rule for v in r.results[c].violations}) for c in r.violated("theorem1") if specs[c] == "theorem1"}
    out["rejected"] = refusal is not None; out["open"] = r.open_reasons("theorem1") if refusal is None else []
    return out


def task(t):
    if "torch" not in globals(): load()
    try: return one(*t)
    except Exception as e: return {"seed": t[0], "arm": t[1], "control": t[2], "outcome": "driver_error", "detail": f"{type(e).__name__}: {e}"[:500], "trace": traceback.format_exc()[-2000:]}


def run(a, arms, faults):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(a.workers, maxtasksperchild=300) as pool:
        for arm in arms:
            path = out / f"{arm}.jsonl"
            if path.exists(): print("kept", path.name, flush=True); continue
            rows, seed = [], 0
            while sum(r["outcome"] in ("agree", "counterexample") for r in rows) < a.accepted:
                rows += pool.map(task, [(s, arm, False) for s in range(seed, seed + 32 * a.workers)], chunksize=4); seed += 32 * a.workers
            kept, k = [], 0
            for r in rows:
                kept.append(r); k += r["outcome"] in ("agree", "counterexample")
                if k == a.accepted: break
            controls = pool.map(task, [(r["seed"], arm, True) for r in kept if r["outcome"] in ("agree", "counterexample")], chunksize=4) if arm in faults else []
            tmp = path.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in kept + controls)); tmp.rename(path)
            print(f"{path.name}: {len(kept)} seeds, {len(controls)} controls in {time.time() - t0:.0f} s", dict(Counter(r["outcome"] for r in kept)), flush=True)


def table(a):
    out = Path(a.out); doc = {}
    for path in sorted(out.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.open()]; mine = [r for r in rows if not r["control"]]; controls = [r for r in rows if r["control"]]
        differ = [r for r in mine if r["outcome"] == "counterexample"]; agree = [r for r in mine if r["outcome"] == "agree"]; built = [c for c in controls if c["outcome"] in ("agree", "counterexample")]
        hit, strict = (lambda rs: sum(bool(r.get("rejected")) for r in rs)), (lambda rs: sum(bool(r.get("strict")) for r in rs))
        doc[path.stem] = {"seeds": len(mine), "accepted": len(differ) + len(agree), "differ": len(differ), "differ_flagged": hit(differ), "differ_strict": strict(differ), "agree": len(agree), "agree_flagged": hit(agree),
            "agree_strict": strict(agree), "controls": len(built), "controls_differ": sum(c["outcome"] == "counterexample" for c in built), "controls_flagged": hit(built), "controls_strict": strict(built),
            "network_mismatches": sum(bool(r.get("network_mismatches")) for r in rows), "check_did_not_run": sum(r["outcome"] in ("agree", "counterexample") and r.get("check") != "ran" for r in rows),
            "windows_compared": sum(r.get("windows", 0) for r in rows), "missed": [r["seed"] for r in differ if not r.get("rejected")][:20], "several_passes": sum(r.get("passes", 0) > 1 for r in differ + agree),
            "rules_differ": dict(Counter(f"{c} {x}" for r in differ for c, xs in r.get("violated", {}).items() for x in xs)), "open": dict(Counter(o for r in agree + built if not r.get("rejected") for o in r.get("open", []))),
            "most_events_per_step": max([r.get("events_per_step") or 0 for r in rows]), "check_s_median": statistics.median([r["check_s"] for r in rows if "check_s" in r] or [0]), "outcomes": dict(Counter(r["outcome"] for r in mine)), "control_outcomes": dict(Counter(r["outcome"] for r in controls))}
    keys = ("seeds", "accepted", "differ", "differ_flagged", "differ_strict", "agree", "agree_flagged", "agree_strict", "controls", "controls_differ", "controls_flagged", "controls_strict", "network_mismatches", "check_did_not_run", "windows_compared")
    doc["all"] = {k: sum(d[k] for d in doc.values()) for k in keys}; (out / "table.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(f"{'':20}" + " ".join(f"{k[:14]:>14}" for k in keys))
    for name, d in doc.items(): print(f"{name:20}" + " ".join(f"{d[k]:>14}" for k in keys))
    for name, d in doc.items():
        if name != "all": print(name, "|", d["rules_differ"], "| missed:", d["missed"], "| open:", d["open"], "| outcomes", d["outcomes"], d["control_outcomes"], "| events", d["most_events_per_step"], "| check s", d["check_s_median"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--out", required=True); ap.add_argument("--accepted", type=int, default=500); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--arms", default=""); a = ap.parse_args()
    if a.mode == "table": table(a); sys.exit(0)
    load(); clean = [n for n in ARMS if n.startswith("on_event")]; run(a, a.arms.split(",") if a.arms else [*clean, *EVENT_FAULTS], set(EVENT_FAULTS))
