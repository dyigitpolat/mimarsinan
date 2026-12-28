""
import sys, traceback
from lib import *


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def random_ir(case, platform):
    ""
    from mimarsinan.mapping.ir import ComputeOp
    from mimarsinan.mapping.ir_mapping_class import IRMapping
    from mimarsinan.mapping.lanes.declaration import lanes_executed
    from mimarsinan.mapping.latency.ir import IRLatency
    from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
    from mimarsinan.mapping.support.wide_layers import WideLayerSplit
    g = resolve_platform_mapping_params(list(platform["cores"]), allow_coalescing=bool(platform.get("allow_coalescing")))
    bits, walk = int(platform.get("weight_bits") or 8), case.network.mapper_repr
    if hasattr(walk, "assign_perceptron_indices"):
        walk.assign_perceptron_indices()
    with contextlib.redirect_stdout(io.StringIO()):
        ir = IRMapping(q_max=float(2 ** (bits - 1) - 1), firing_mode="Default", max_axons=g.effective_max_axons,
                       max_neurons=g.effective_max_neurons, allow_coalescing=g.allow_coalescing,
                       hardware_bias=g.hardware_bias, wide_layers=WideLayerSplit.of(platform)).map(walk)
        IRLatency(ir).calculate()
    lanes = lanes_executed(platform)
    if lanes is None:
        return ir
    from mimarsinan.mapping.lanes.install import lane_core_geometry
    from mimarsinan.mapping.lanes.ir.fusion import fuse_ir_lanes
    from mimarsinan.mapping.lanes.ir.reduction_banks import declared_reduction_banks
    from mimarsinan.mapping.lanes.plan import plan_lanes
    axons, neurons = lane_core_geometry(platform)
    fuse_ir_lanes(ir, plan_lanes(walk, lanes), first_owner=len(list(walk.get_perceptrons())), max_axons=axons,
                  max_neurons=neurons, reduction_banks=declared_reduction_banks(platform))
    IRLatency(ir).calculate()
    return ir


def written(passes, platform):
    ""
    from mimarsinan.deployment_record.introspection import scaling_ladder_reading as reading
    n, size, (most, _source) = reading.period_writes(passes, platform, platform.get("weight_bits"))
    return {"writing_passes": n, "written_bytes": size, "most_writes_of_a_cell": most}


def compare(built, scheduled, platform):
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes
    from unit.mapping.lanes.lane_planes import period_rows
    rb, rc = mapping_program_passes(built), scheduled.facts.passes
    b, c = period_rows(rb), period_rows(rc)
    out = {"equal": {k: b[k] == c[k] for k in b}, "built": {}, "estimate": {}}
    for side, rows, passes in (("built", b, rb), ("estimate", c, rc)):
        out[side] = {"passes": rows["passes"], "most_cores": max(rows["tiles"]), "cells_loaded": sum(x for x, w in zip(rows["cells"], rows["written"]) if w), **written(passes, platform)}
    out["agree"] = all(out["equal"].values()) and out["built"] == out["estimate"]
    if not out["agree"]:
        out["first_differences"] = {k: [(i, x, y) for i, (x, y) in enumerate(zip(b[k], c[k])) if x != y][:4] for k in ("tiles", "cells", "written")}
    return out


def sample(network, chip, cores, order, departure=False):
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    case = Case(network, chip, departure); platform = case.platform(cores, order, stores_of(chip)[0], 1); r = {}
    t = time.time(); census = case.census(cores); scheduled = case.plan(census, cores, order); r["estimate_s"] = round(time.time() - t, 1)
    r["plan"] = {"digest": digest_of(scheduled), **loaded(scheduled)}
    t = time.time(); ir = random_ir(case, platform); r["mapping_s"] = round(time.time() - t, 1)
    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        built = by_name(lambda: build_hybrid_mapping_for_pipeline(ir, platform), "build")
    r["build_s"] = round(time.time() - t, 1); t = time.time(); r["comparison"] = compare(built, scheduled, platform); r["compare_s"] = round(time.time() - t, 1)
    return r


def trained(key, cores, order, run):
    import glob, pickle
    from types import SimpleNamespace
    from mimarsinan.certification.program_check import check_deployment
    from mimarsinan.certification.program_check import declaration_from_config
    from mimarsinan.mapping.ir.core_law import graph_carries_laws
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    case = Case(key, TRAINED_CHIP); platform = case.platform(cores, order, "own", 1); r = {"run": run}
    t = time.time(); census = case.census(cores); scheduled = case.plan(census, cores, order); r["estimate_s"] = round(time.time() - t, 1)
    r["plan"] = {"digest": digest_of(scheduled), **loaded(scheduled)}
    t = time.time(); run = Path(run)
    ir = pickle.loads((run / "Soft Core Mapping.ir_graph.pickle").read_bytes()); free = pickle.loads((run / "Soft Core Mapping.ir_graph_unbounded.pickle").read_bytes())
    r["load_s"] = round(time.time() - t, 1); t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        built = by_name(lambda: build_hybrid_mapping_for_pipeline(ir, platform), "build")
    r["build_s"] = round(time.time() - t, 1); t = time.time(); r["comparison"] = compare(built, scheduled, platform); r["compare_s"] = round(time.time() - t, 1); print(json.dumps(r, default=str)[:1500], rss(), flush=True)
    config = dict(platform); doc = case.document
    from mimarsinan.config_schema.runtime import run_config
    pc = copy.deepcopy(doc["platform_constraints"]); pc.pop("pipelined_multiplexing", None); pc.update(ORDERS[order]); pc["target_overrides"]["cores"]["value"][0]["count"] = int(cores)
    flat = {**run_config(copy.deepcopy(doc["deployment_parameters"]), pc), **platform, "input_shape": (3, 32, 32), "device": "cpu", "num_classes": 100}
    pipeline = SimpleNamespace(config=flat, working_directory="/tmp", reporter=None)
    from mimarsinan.pipelining.core.gates.static_program_gate import deployed_executor
    t = time.time()
    report = check_deployment(built, ir_graph=ir, declaration=declaration_from_config(flat, cores=platform["cores"], has_laws=graph_carries_laws(ir)),
                              unbounded_ir=free.get("ir") if isinstance(free, dict) else free, executor=deployed_executor(pipeline))
    r["check_s"] = round(time.time() - t, 1); r["check"] = {"theorem1": report.theorem1, "proposition2": report.proposition2, "open": {k: report.open_reasons(k) for k in ("theorem1", "proposition2")}, "failures": report.failures_by_condition()}
    return r


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]; out = Path(args[-1]); T0 = time.time(); r = {"args": args[:-1], "mode": mode}
    try:
        r.update(sample(args[0], args[1], int(args[2]), args[3], len(args) > 5 and args[4] == "dep") if mode == "sample" else trained(args[0], int(args[1]), args[2], args[3]))
    except Refused as e: r["refusal"] = e.mark
    except Exception as e: r["error"] = f"{type(e).__name__}: {e}"[:2000]; r["trace"] = traceback.format_exc()[-3500:]
    r["wall_s"] = round(time.time() - T0, 1); r["peak_gb"] = rss(); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: v for k, v in r.items() if k != "trace"}, default=str)[:1800], flush=True)
