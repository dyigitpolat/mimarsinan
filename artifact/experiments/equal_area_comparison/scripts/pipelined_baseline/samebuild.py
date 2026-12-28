""
import hashlib, json, pickle, sys, time, os
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); from nets import *
sys.path[:0] = [str(R / "priced_results/scripts"), str(Path(os.environ["WT"]) / "scripts")]
os.environ["K"] = str(R / "priced_results"); os.environ.setdefault("OUT", str(PB / "tmp"))
VOLATILE = ("build_token", "source_ir_build_token", "_consumer_counts_cache", "_carried_output_cache")


def digest(o, memo):
    if o is None or isinstance(o, (bool, int, float, str, bytes, np.generic)): return hashlib.sha256(f"{type(o).__name__}:{o!r}".encode()).digest()
    k = id(o); hit = memo.get(k)
    if hit is not None: return hit[1]
    h = hashlib.sha256(type(o).__name__.encode())
    if type(o).__module__.startswith("torch") and hasattr(o, "detach"): a = o.detach().cpu().numpy(); h.update(f"{a.dtype}{a.shape}".encode() + np.ascontiguousarray(a).tobytes())
    elif isinstance(o, np.ndarray):
        h.update(f"{o.dtype}{o.shape}".encode())
        if o.dtype == object: [h.update(digest(v, memo)) for v in o.flatten()]
        else: h.update(np.ascontiguousarray(o).tobytes())
    elif isinstance(o, dict): [h.update(digest(a, memo) + digest(b, memo)) for a, b in o.items()]
    elif isinstance(o, (list, tuple)): [h.update(digest(v, memo)) for v in o]
    elif isinstance(o, (set, frozenset)): [h.update(q) for q in sorted(digest(v, memo) for v in o)]
    else:
        names = sorted(set(getattr(o, "__dict__", ())) | {s for c in type(o).__mro__ for s in ((c.__slots__,) if isinstance(getattr(c, "__slots__", ()), str) else getattr(c, "__slots__", ()))})
        seen = 0
        for n in names:
            if n in VOLATILE or n in ("__dict__", "__weakref__") or not hasattr(o, n): continue
            seen += 1; h.update(n.encode() + digest(getattr(o, n), memo))
        if not seen: h.update(repr(o).encode() if " at 0x" not in repr(o) else b"")
    memo[k] = (o, h.digest()); return memo[k][1]


def program(m):
    memo = {}; stages = [digest(s, memo).hex() for s in m.stages]; rest = {k: digest(v, memo).hex() for k, v in vars(m).items() if k != "stages" and k not in VOLATILE}
    return dict(stages=len(stages), sha256=hashlib.sha256("".join(stages).encode() + json.dumps(rest, sort_keys=True).encode()).hexdigest(), stage_digests=stages, rest=rest)


def main():
    which, out = sys.argv[1], Path(sys.argv[2]); t0 = time.time(); import klib
    from price40 import P40
    from mimarsinan.deployment_record.build.program_census import mapping_program_passes
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    from plan_rows import period_rows
    if which == "big1": base_tag, doc, cores = "x1", json.loads((PB / f"configs/{row_key('big1', 1)}.json").read_text()), 740
    else: base_tag, doc, cores = which, b3.document(which, 1)[0], 242
    key = b3.row_key(base_tag, 1); W = next((B3 / "out/run/runs" / key).glob("*_phased_deployment_run")); pc = doc["platform_constraints"]; P = P40(b3.NETS[base_tag][4]); tc = P.tc; C = [{"count": cores, "has_bias": True, "max_axons": 256, "max_neurons": 64}]; res = dict(design=which, network=b3.NETS[base_tag][0], cores=cores, b3_row=key, tree=klib.commit(), estimate={}, built={})
    ir = pickle.load(open(W / "Soft Core Mapping.ir_graph.pickle", "rb")); base = json.loads((W / "Model Configuration.platform_constraints_resolved.json").read_text()); keys = ("layer_replication", "layer_copies", "wavefront_group_cores", "wavefront_group_ends", "max_schedule_passes", "cores")
    for buf in (32768, 40960):
        decl = {k: v for k, v in pc.items() if k not in ("target", "target_overrides", "quantizer_state")}; decl.update(carry_input_slots=16, carry_buffer_bytes=buf)
        pl = tc.platform(klib.ROW, cores=C, declare=decl); cen = tc.LD.shape_census(P.net, pl); sch, mark = tc.schedule(P.net, cen, pl, tc.LD.packed_tiles(cen, pl), 3000.0); rows = sch.facts.passes.rows
        res["estimate"][buf] = dict(refusal=str(mark or sch.refusal or "") or None, passes=len(rows), sha256=hashlib.sha256(json.dumps(period_rows(sch.facts.passes)).encode()).hexdigest(), rows_sha256=hashlib.sha256("|".join(digest(r, {}).hex() for r in rows).encode()).hexdigest(), carry={k: v for k, v in (sch.facts.carry or {}).items() if isinstance(v, int)})
        p = {k: v for k, v in base.items() if k not in keys} | {k: pc[k] for k in keys if k in pc} | {"cores": C, "carry_buffer_bytes": buf}; m = build_hybrid_mapping_for_pipeline(ir, p); q = program(m); b = mapping_program_passes(m)
        res["built"][buf] = {k: v for k, v in q.items() if k != "stage_digests"} | dict(passes=len(b.rows), rows_sha256=hashlib.sha256(json.dumps(period_rows(b)).encode()).hexdigest()); st = q["stage_digests"]
        if buf == 32768: first = st
        else: res["stages_that_differ_between_the_buffers"] = sum(x != y for x, y in zip(first, st)) + abs(len(first) - len(st))
        print(which, buf, res["estimate"][buf]["passes"], res["built"][buf]["sha256"][:16], round(time.time() - t0), "s", flush=True); del m
    if which != "big1":
        q = program(pickle.load(open(W / "hybrid_mapping.pickle", "rb"))); res["b3_program"] = {k: v for k, v in q.items() if k != "stage_digests"}; res["stages_that_differ_from_b3"] = sum(x != y for x, y in zip(first, q["stage_digests"])) + abs(len(first) - len(q["stage_digests"]))
    e, u = res["estimate"], res["built"]; res["same_plan"] = e[32768]["sha256"] == e[40960]["sha256"] and e[32768]["rows_sha256"] == e[40960]["rows_sha256"]; res["same_program"] = u[32768]["sha256"] == u[40960]["sha256"]; res["same_as_b3"] = None if which == "big1" else u[40960]["sha256"] == res["b3_program"]["sha256"]
    res["built_equals_estimate"] = all(u[x]["rows_sha256"] == e[x]["sha256"] for x in e); res["s"] = round(time.time() - t0); out.write_text(json.dumps(res, indent=1)); print({k: res[k] for k in ("design", "same_plan", "same_program", "same_as_b3", "built_equals_estimate", "s")} | {k: v for k, v in res.items() if k.startswith("stages_")}, flush=True)


if __name__ == "__main__": main()
