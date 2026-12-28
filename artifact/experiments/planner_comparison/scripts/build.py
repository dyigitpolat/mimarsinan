""
import argparse, contextlib, io, json, resource, sys, time, traceback, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import *


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("chip"); ap.add_argument("B", type=int); ap.add_argument("planner"); ap.add_argument("plan", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--size", type=int, default=224); ap.add_argument("--inputs", type=int, default=0); ap.add_argument("--no-strict", action="store_true"); ap.add_argument("--replan", action="store_true"); a = ap.parse_args()
    start = time.time(); inputs = a.inputs or max(2, a.B)
    out = dict(job=f"build:r18:{a.chip}:{a.B}:{a.planner}", chip=a.chip, arrays=CHIPS[a.chip], B=a.B, planner=a.planner, size=a.size, inputs=inputs, stages=[], code=code_state())

    def stage(name, **facts):
        out["stages"].append({"stage": name, "t_s": round(time.time() - start, 1), "peak_gb": rss(), **facts})
        write_json(a.out.with_suffix(".partial"), out); print(json.dumps(out["stages"][-1], default=str)[:700], flush=True)

    first = same_as(json.loads(a.plan.read_text()), a.planner)
    if first != a.planner and not a.replan: write_json(a.out, dict(job=out["job"], same_as=first, code=out["code"])); print("the same program as", first, flush=True); return 0
    cores = CHIPS[a.chip]; b = Bench("r18", cores)
    import torch, torchvision
    from mimarsinan.certification.program_check import CheckDeclaration, check_deployment
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
    from mimarsinan.deployment_record.build.pass_carry import candidate_carry_census
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes, record_program_passes
    from mimarsinan.deployment_record.build.write_census import period_census
    from mimarsinan.deployment_record.design_point.pricing import executed_record
    from mimarsinan.deployment_record.introspection import scaling_ladder as LD
    from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
    from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
    from mimarsinan.mapping.support.schedule.pass_carry import pass_carry_census
    from mimarsinan.mapping.support.host_kernel_evaluation import PER_SAMPLE, declare_host_kernel_evaluation
    from mimarsinan.mapping.support.wavefront_stages import stage_groups
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    from unit.certification.program_check.source_run_vehicles import VALUE_EXECUTOR
    from unit.certification.program_check.unit_vehicles import VALUE
    from unit.chip_simulation.value_run.integer_programs import integer_inputs
    from unit.mapping.lanes.lane_planes import STEPS, TRANSFER, ladder, network_of, period_rows
    from unit.mapping.lanes.lane_programs import build_lane_program

    planned = json.loads(a.plan.read_text())["planners"][a.planner]; keys = b.declare(a.B, planned["declaration"])
    base = b.tc.platform(b.row, declare=b.declare(1)); base.pop("quantizer_state", None)
    shape, classes = (3, a.size, a.size), 1000

    def lane_program(platform):
        torch.manual_seed(0); model = torchvision.models.resnet18(num_classes=classes).eval()
        g = resolve_platform_mapping_params(platform["cores"], allow_coalescing=bool(platform.get("allow_coalescing")))
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            made = build_lane_program(model, shape, num_classes=classes, platform=dict(platform), weight_bits=int(platform["weight_bits"]), max_axons=g.effective_max_axons, max_neurons=g.effective_max_neurons, hardware_bias=g.hardware_bias, allow_coalescing=g.allow_coalescing)
        declare_host_kernel_evaluation(made.ir, PER_SAMPLE)
        return made

    program = lane_program(base); stage("network mapped", ir_nodes=len(program.ir.nodes))
    if a.replan:
        from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
        from mimarsinan.mapping.support.pipelined_multiplexing import census_producers
        from mimarsinan.search.problems.partition import PLANNERS, ChipCores, PartitionProblem
        c = LD.shape_census(network_of(program, classes), base); w = wires_of(c); soft = list(c.softcores)
        q = PLANNERS[a.planner](PartitionProblem(soft, census_producers(w, len(soft)), ChipCores(LayoutHardCoreType(AXONS, NEURONS, cores), 4, bool(base["allow_coalescing"]), bool(base["allow_neuron_splitting"])), b.times(a.B)[0], a.B, w.spec_runs))
        planned = plan_record(q, a.B, 0); keys = b.declare(a.B, planned["declaration"])
    platform = b.tc.platform(b.row, declare=keys); platform.pop("quantizer_state", None)
    network = network_of(program, classes); census = LD.shape_census(network, platform); soft = list(census.softcores)
    scheduled = LD.schedule_program(network, census, platform, ladder().program_facts, tiles=LD.packed_tiles(census, platform))
    if scheduled.refusal is not None:
        out["refusal"] = scheduled.refusal; stage("the estimate refuses the plan"); write_json(a.out, out); return 1
    stage("estimate", passes=len(scheduled.facts.passes.rows))
    with contextlib.redirect_stdout(io.StringIO()):
        mapping = build_hybrid_mapping_for_pipeline(program.ir, platform)
    stage("program built", neural_stages=sum(s.kind == "neural" for s in mapping.stages))
    bits = int(platform["weight_bits"]); cap = {(AXONS, NEURONS): cores}; period = lambda p, **k: period_census(p, weight_bits=bits, capacity=cap, **k).census
    total = lambda c: sum(p.payload_bytes for p in c.passes); built = mapping_program_passes(mapping); cr, br = period_rows(scheduled.facts.passes), period_rows(built)
    record = executed_record(mapping, platform, weight_bits=bits, label="F4", timesteps=STEPS, pass_transfer=TRANSFER); sealed = record_program_passes(record)
    out["equal"] = {k: cr[k] == br[k] for k in cr}
    out["equal"]["carried values"] = candidate_carry_census(soft, scheduled.noc, timesteps=STEPS, pass_transfer=TRANSFER) == pass_carry_census(mapping.stages, STEPS, TRANSFER, groups=stage_groups(mapping.stages))
    out["equal"]["passes as planned"] = br["passes"] == planned["passes"]
    out["writes"] = dict(planned_per_run=planned["written_bytes"], estimate_per_run=total(period(scheduled.facts.passes)), built_per_run=total(period(built)), record_per_run=total(period(sealed)), record_first_load=total(period(sealed, every_core=True)))
    out["equal"]["written bytes as planned"] = len({float(v) for k, v in out["writes"].items() if k != "record_first_load"}) == 1
    out["passes"], out["stationary_layers"] = br["passes"], planned["stationary"]
    stage("program against the estimate", equal=out["equal"], writes=out["writes"])
    x = integer_inputs(program, inputs, seed=1)
    with torch.no_grad(): got = ValueHybridCoreFlow(mapping, dtype=torch.float64, device="cpu")(x.double())
    stage("outputs of the program"); codes, steps = run_golden(mapping, x); gold = torch.as_tensor(codes * steps).double().reshape(got.shape); stage("int64 reference")
    identity = build_identity_hybrid_mapping(ir_graph=program.ir)
    with torch.no_grad(): want = ValueHybridCoreFlow(identity, dtype=torch.float64, device="cpu")(x.double()).reshape(got.shape)
    out["outputs"] = dict(compared=int(want.numel()), nonzero=int((want != 0).sum()), distinct_inputs=len({bytes(v.numpy().tobytes()) for v in x}), differing_program=int((got != want).sum()), differing_int64=int((gold != want).sum()))
    stage("outputs compared", **out["outputs"])
    declaration = CheckDeclaration(core_types=tuple(dict(c) for c in platform["cores"]), **VALUE)
    t = time.time(); report = check_deployment(mapping, ir_graph=program.ir, declaration=declaration)
    out["static_check"] = dict(wall_s=round(time.time() - t, 1), theorem1=report.established("theorem1"), failures=report.failures_by_condition()); stage("static check", **out["static_check"])
    out["verified"] = bool(all(out["equal"].values()) and out["static_check"]["theorem1"] and not out["outputs"]["differing_program"] and not out["outputs"]["differing_int64"])
    write_json(a.out, {**out, "strict_check": {"for_every_input": None, "note": "not finished"}})
    if not a.no_strict:
        try:
            free = dict(base, cores=[{**base["cores"][0], "max_axons": 1 << 20, "max_neurons": 1 << 20, "count": 1}])
            unbounded = lane_program(free).ir; t = time.time(); r = check_deployment(mapping, ir_graph=program.ir, declaration=declaration, identity=identity, unbounded_ir=unbounded, executor=VALUE_EXECUTOR)
            out["strict_check"] = dict(wall_s=round(time.time() - t, 1), for_every_input=r.verified_for_every_input("theorem1"), open=[str(v)[:200] for v in r.open_reasons("theorem1")][:6], failures=r.failures_by_condition())
        except Exception as e:
            out["strict_check"] = dict(for_every_input=False, error=f"{type(e).__name__}: {e}"[:1200], trace=traceback.format_exc()[-1500:])
        stage("strict static check", **{k: v for k, v in out["strict_check"].items() if k != "trace"})
    out.update(wall_s=round(time.time() - start, 1), peak_gb=rss()); write_json(a.out, out); a.out.with_suffix(".partial").unlink(missing_ok=True); print("verified", out["verified"], out["wall_s"], out["peak_gb"], flush=True); return 0 if out["verified"] else 1


if __name__ == "__main__": raise SystemExit(main())
