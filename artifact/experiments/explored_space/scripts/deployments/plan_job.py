""
import sys, traceback
from lib5 import *
import build as B


def cross_two_inputs(program) -> str:
    ""
    for stage in reversed([s for s in program.stages if s.kind == "neural"]):
        for at, core in enumerate(stage.hard_core_mapping.cores):
            grid = np.asarray(core.get_core_matrix()); src = core.axon_sources
            rows = [a for a in range(len(src)) if not src[a].is_off_ and not src[a].is_always_on_ and np.any(grid[a] != 0)]
            for a, b in zip(rows, rows[1:]):
                if src[a] != src[b] and np.any(grid[a] != grid[b]):
                    src[a], src[b] = src[b], src[a]; core._axon_source_spans = None
                    return f"stage {stage.name}, core {at}: the sources of rows {a} and {b} are exchanged"
    raise SystemExit("no core can take the fault")


def host_operations(program) -> dict:
    out = {}
    for s in program.stages:
        if s.kind != "neural":
            k = s.compute_op.op_type; out[k] = out.get(k, 0) + 1
    return out


def job(rec, key, cores, order, digest, folder, fault):
    from mimarsinan.mapping.packing.hybrid_hardcore_mapping import build_identity_hybrid_mapping
    from mimarsinan.pipelining.core.gates.static_program_gate import run_static_program_check
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    case = X.Case(key, X.TRAINED_CHIP); platform = case.platform(cores, order)

    census = rec.step("layout", lambda: case.census(cores)); planned = rec.step("plan", lambda: case.plan(census, cores, order))
    rec["digest"] = {"expected": digest, "found": X.digest_of(planned)}; rec["digest"]["equal"] = rec["digest"]["found"] == digest
    rec["x_w"], rec["plan"], rec["checkpoint"] = census.logical_cells / (cores * 256 * 256), {"content": X.content_of(planned), **X.loaded(planned)}, case.checkpoint

    work = folder / "programs" / rec["name"]; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    doc = document(case, cores, order, work / "run"); X.write_json(work / "document.json", doc)
    pipe = rec.step("soft core mapping", lambda: mapped(rec, key, doc)); resolved = pipe.cache.get("Model Configuration.platform_constraints_resolved")
    plain = lambda p: json.loads(json.dumps(dict(p), sort_keys=True, default=str)); a, b = plain(resolved), plain(platform)
    rec["platform_keys_that_differ"] = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    rec["host_kernel_evaluation"] = pipe.config.get("host_kernel_evaluation")
    ir, free = entry(pipe, "ir_graph"), entry(pipe, "ir_graph_unbounded")
    if free.get("ir") is None: raise RuntimeError(f"no mapping without core limits: {free.get('note')}")
    def build():
        with contextlib.redirect_stdout(io.StringIO()): return X.by_name(lambda: build_hybrid_mapping_for_pipeline(ir, resolved, pipeline_config=pipe.config), "build")
    t = time.time(); program = rec.step("build", build); wall = time.time() - t
    rec["comparison"] = rec.step("compare with the estimate", lambda: B.compare(program, planned, platform)); neural = [s for s in program.stages if s.kind == "neural"]
    rec["built"] = {"passes": len(neural), "host_operations": host_operations(program), "soft_cores": len(ir.get_neural_cores())}
    del planned, census; release()
    path = work / "program.pickle"
    def save():
        with open(path, "wb") as f: pickle.dump(program, f, protocol=pickle.HIGHEST_PROTOCOL)
    rec.step("save", save); rec["program"] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha_file(path)}
    if fault: rec["fault"] = cross_two_inputs(program)

    report, records = rec.step("static check", lambda: run_static_program_check(pipe, ir, program, cores=resolved["cores"], compile_wall_s=wall, unbounded_ir=free["ir"], law_inputs=free.get("law_inputs")))
    if report is None: raise RuntimeError(f"the static check did not run: {records[0]}")
    rec["static"] = {"theorem1": report.theorem1, "proposition2": report.proposition2, "reference": report.reference, "verified_for_every_input": {t: report.verified_for_every_input(t) for t in ("theorem1", "proposition2")},
                     "open": {t: report.open_reasons(t) for t in ("theorem1", "proposition2")}, "failures": report.failures_by_condition(), "first": [v.text() for r in report.results.values() for v in r.violations[:2]][:6], "counts": dict(report.counts)}
    del report, ir; release()

    x, _y = images(key); x = x[:IMAGES]; got = rec.step("outputs", lambda: outputs(program, x)); del program, neural; release()
    want = rec.step("outputs without core limits", lambda: outputs(build_identity_hybrid_mapping(ir_graph=free["ir"]), x))
    np.save(work / "outputs.npy", got); np.save(work / "outputs_without_core_limits.npy", want); rec["outputs"] = {**difference(got, want), "distinct_values": int(np.unique(got).size), "largest": float(np.abs(want).max())}
    row = VERIFIED_ROW[key] / "packed_fp64.npy"; rec["against_the_row_with_the_accuracy"] = {"row": str(row.parent), **difference(got, np.load(row)[:IMAGES])}


if __name__ == "__main__":
    key, cores, order, digest, folder = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]).resolve(); smoke, fault = "--smoke" in sys.argv, "--fault" in sys.argv
    name = f"{key}_{cores}_{order}" + ("_fault" if fault else "")
    rec = Record(folder / "plans" / f"{name}.json", format="v5-plan/1", record=not (smoke or fault), name=name, network=key, cores=cores, order=order, state=code_state(), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        job(rec, key, cores, order, digest, folder, fault); rec["ended"] = "complete"
    except X.Refused as e: rec["ended"], rec["refusal"] = "refused", e.mark
    except Exception as e:
        rec["ended"], rec["error"], rec["trace"] = "error", f"{type(e).__name__}: {e}"[:2000], traceback.format_exc()[-5000:]; print(rec["trace"], flush=True)
    rec.save(); print(json.dumps({k: rec.get(k) for k in ("name", "ended", "error", "refusal", "digest", "comparison", "built", "outputs", "against_the_row_with_the_accuracy", "platform_keys_that_differ", "wall_s", "peak_gb")}, default=str)[:4000], flush=True)
    if "static" in rec: print(json.dumps({k: rec["static"][k] for k in ("theorem1", "verified_for_every_input", "open", "failures", "first")})[:3000], flush=True)
    sys.exit(0 if rec["ended"] == "complete" else 1)
