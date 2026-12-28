""
import hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, torch
import lib as L

CALIBRATION, IMAGES, BATCH = 8, 8, 4


def neurram(rec, name, side):
    model, facts = L.load_network(name, side); rec.update(facts)
    flow = rec.step("convert", lambda: L.convert(model, side)); network = L.ladder_network(name, flow, side)
    rec["conversion"], rec["host_census"] = network.conversion, network.host_census
    L.plan(rec, "neurram", network, L.chip(L.NEURRAM))


def integer(rec, name, side):
    from mimarsinan.certification import program_check
    from mimarsinan.mapping.ir.core_law import graph_carries_laws
    from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
    model, facts = L.load_network(name, side); rec.update(facts)
    platform = L.chip(L.CHIP, activation_bits=8, readout_law=dict(L.LAW), bias_resolution="law", weight_scale_rule="fractional")
    flow = rec.step("quantize", lambda: L.quantized_flow(model, side, platform, CALIBRATION))
    network = L.ladder_network(name, flow, side); rec["conversion"], rec["host_census"] = network.conversion, network.host_census
    scheduled = L.plan(rec, "generic", network, platform)
    if scheduled is None:
        rec["result"] = "not mapped"; return
    if os.environ.get("C2_PLAN_ONLY"): rec["result"] = "plan only, the build is above the protocol's limits"; return
    planned = rec["plan"]["generic"]; del scheduled, network; L.release()
    reference = L.copy.deepcopy(flow)
    ir, _ = rec.step("ir", lambda: L.integer_ir(flow, platform, True)); del flow, model; L.release()
    built = rec.step("build", lambda: L.build(ir, platform))
    neural = [s for s in built.stages if s.kind == "neural"]
    rec["built"] = {"passes": len(neural), "host_stages": len(built.stages) - len(neural), "equals_plan": len(neural) == planned["passes"]}
    if os.environ.get("C2_FAULT") == "crossed inputs": rec["fault"] = L.cross_two_inputs(neural[-1])
    free, law_inputs = rec.step("ir without core limits", lambda: L.integer_ir(reference, platform, False)); del reference; L.release()
    decl = program_check.declaration_from_config(platform, cores=platform["cores"], has_laws=graph_carries_laws(ir), backends={})
    report = rec.step("static check", lambda: L.quiet(lambda: program_check.check_deployment(
        built, ir_graph=ir, declaration=decl, unbounded_ir=free, executor=L.executor(), law_inputs=law_inputs)))
    rec["static"] = {"theorem1": report.theorem1, "proposition2": report.proposition2, "open": {t: report.open_reasons(t) for t in ("theorem1", "proposition2")},
                     "verified_for_every_input": {t: report.verified_for_every_input(t) for t in ("theorem1", "proposition2")},
                     "failures": report.failures_by_condition(), "first": [v.text() for r in report.results.values() for v in r.violations[:2]][:8],
                     "counts": {k: v for k, v in report.counts.items()}}
    del report; L.release()
    x = L.images(side, IMAGES); got = rec.step("outputs", lambda: L.outputs(built, x, BATCH)); del built, ir; L.release()
    want = rec.step("outputs without core limits", lambda: L.outputs(build_identity_hybrid_mapping(ir_graph=free), x, BATCH))
    rec["outputs"] = {"images": len(x), "values": int(got.size), "differing": int((got != want).sum()), "distinct": int(np.unique(got).size), "largest": float(abs(want).max())}


def real(rec, name, side):
    ""
    from mimarsinan.certification.value_certificate import certify_twin_flow_values, exposed_nodes, value_edge_atol
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC
    from mimarsinan.torch_mapping.value_parity.value_program import fp64_identity_program
    ref = json.loads((L.HERE / "refs" / f"{L.export_of(name, side)}.json").read_text()); want = np.load(L.HERE / "refs" / f"{ref['stem']}.npy")
    if hashlib.sha256(want.tobytes()).hexdigest() != ref["outputs_sha256"]: raise SystemExit("REFUSED: the reference outputs changed")
    model, facts = L.load_network(name, side); rec.update(facts, reference={k: ref[k] for k in ("stem", "onnx_sha256", "repairs")})
    if facts["weights_digest"] != ref["weights_digest"]: raise SystemExit("REFUSED: the exported weights are others")
    platform = L.chip(L.CHIP); flow = rec.step("convert", lambda: L.convert(model, side))
    network = L.ladder_network(name, flow, side); rec["conversion"], rec["host_census"] = network.conversion, network.host_census
    rec["accepted"] = bool(network.conversion["certified"])
    if not rec["accepted"]: rec["result"] = "the toolchain does not certify the conversion"; return
    scheduled = L.plan(rec, "generic", network, platform)
    if scheduled is None:
        rec["result"] = "not mapped"; return
    if os.environ.get("C2_PLAN_ONLY"): rec["result"] = "plan only, the build is above the protocol's limits"; return
    planned = rec["plan"]["generic"]; del scheduled, network; L.release()
    ir = rec.step("ir", lambda: L.real_ir(flow, platform)); del flow, model; L.release(); built = rec.step("build", lambda: L.build(ir, platform))
    neural = [s for s in built.stages if s.kind == "neural"]; hosts = {}
    for s in built.stages:
        if s.kind != "neural": hosts[s.compute_op.op_type] = hosts.get(s.compute_op.op_type, 0) + 1
    rec["built"] = {"passes": len(neural), "host_stages": len(built.stages) - len(neural), "equals_plan": len(neural) == planned["passes"], "host_operations": hosts}
    x = L.images(side, 200)
    def own_check():
        c, detail = certify_twin_flow_values(fp64_identity_program(ir, exposed=exposed_nodes(built)), ValueHybridCoreFlow(built, device="cpu", dtype=VALUE_ARITHMETIC.core_dtype),
                                             x[:2].double(), atol=value_edge_atol(False))
        return {"passed": bool(c.passed), "summary": c.summary(), "detail": detail}
    rec["own_check"] = rec.step("own check", own_check); del ir; L.release()
    n = len(x); got = rec.step("outputs", lambda: L.outputs(built, x, 50 if side == 32 else 40)); want = want.astype(np.float64)
    error = abs(got - want).max(1) / abs(want).max(1); missed = [int(i) for i in np.flatnonzero(error > 1e-5)]; decided = 0
    if missed:
        exact = rec.step("float64 decision", lambda: L.exact_outputs(ref["stem"], missed)); wide = abs(got[missed] - exact).max(1) / abs(exact).max(1)
        decided = int((wide <= 1e-5).sum()); rec["float64"] = {"inputs": missed, "relative_error": [float(v) for v in wide]}
    rec["outputs"] = {"images": n, "within_1e5": int((error <= 1e-5).sum()), "largest_relative_error": float(error.max()), "same_decision": int((got.argmax(1) == want.argmax(1)).sum()),
                      "missed": missed, "within_1e5_in_float64": decided}


KINDS = {"neurram": neurram, "integer": integer, "real": real}
if __name__ == "__main__":
    kind, name, side, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    rec = L.Record(out, key=os.environ.get("C2_KEY"), kind=kind, network=name, side=side, worktree=str(L.WT), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        KINDS[kind](rec, name, side); rec["ended"] = "complete"
    except Exception as e:
        rec["ended"] = "error"; rec["error"] = f"{type(e).__name__}: {e}"[:1500]; rec["trace"] = traceback.format_exc()[-5000:]; print(rec["trace"], flush=True)
    rec.save(); print({k: rec.get(k) for k in ("network", "ended", "error", "wall_s", "peak_gib", "plan", "built", "outputs")}, flush=True)
    if "static" in rec: print({k: rec["static"][k] for k in ("theorem1", "proposition2", "open", "failures", "first")})
