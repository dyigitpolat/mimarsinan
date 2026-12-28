""
import contextlib, hashlib, io, json, os, sys, time
from pathlib import Path
T0 = time.time(); GROUP, NAME, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); PKG = "records/revision/"
sha = lambda v: hashlib.sha256(repr(v).encode()).hexdigest()[:20]


def mapper_plans(repr_):
    ""
    from mimarsinan.mapping.lanes.declaration import parse_lane_declaration
    from mimarsinan.mapping.lanes.plan import plan_lanes
    from mimarsinan.torch_mapping.encoding_layers import host_fed_segment_entries, segment_entry_perceptrons
    order, _, _ = repr_._ensure_exec_graph(); at = {id(n): i for i, n in enumerate(order)}
    holder = {id(n.perceptron): i for i, n in enumerate(order) if getattr(n, "perceptron", None) is not None}
    flat = lambda src: [at[id(s)] for s in (src if isinstance(src, list) else [src])]
    out = {}
    for classes in [None, "L", "LE", "LP", "LEP"]:
        plan = None if classes is None else plan_lanes(repr_, parse_lane_declaration({"classes": list(classes)}))
        absorbed = frozenset() if plan is None else plan.absorbed()
        out[classes or "none"] = {
            "entries": [holder[id(p)] for p in segment_entry_perceptrons(repr_, absorbed)],
            "host_fed": [[holder[id(p)], flat(s)] for p, s in host_fed_segment_entries(repr_, absorbed)],
            "lanes": None if plan is None else [[at[id(n)] if n is not None else None for n in (l.holder, l.add, l.clamp, l.reduce)] + [l.operand_index] for l in plan.perceptron_lanes],
            "pools": None if plan is None else [at[id(l.pool)] for l in plan.pool_lanes],
            "host_adds": None if plan is None else [[at[id(a.add)], at[id(a.holder)], a.reason] for a in plan.host_adds]}
    return {"nodes": len(order), "plans": out}


def late_operands(network, platform):
    ""
    from mimarsinan.deployment_record.introspection.scaling_ladder_lanes import layout_walk
    from mimarsinan.mapping.lanes.shape_walk import LaneWalk
    from mimarsinan.mapping.support.residency_rules import spec_runs
    lanes = LaneWalk.of(network.mapper_repr, platform)
    if lanes is None: return None
    fused = layout_walk(network, platform, wire_census=False, lanes=lanes); free = layout_walk(network, platform, wire_census=False)
    index = fused._node_id_to_softcore_idx; runs = spec_runs(fused); key = {}
    for node, record in lanes.record_of.items():
        if node in index: s = free.layout_softcores[record]; key[node] = (int(s.segment_id or 0), int(s.latency_tag or 0))
    pairs = {(int(s.node_id), node) for node, cols in lanes.operands.items() for s in cols.values() if int(s.node_id) >= 0}
    same = [(p, c) for p, c in pairs if runs[index[p]] == runs[index[c]]]
    level = lambda n: int(fused.layout_softcores[index[n]].latency_tag)
    return {"operand_reads": len(pairs), "in_one_segment": len(same), "producer_inserted": sum(p not in key for p, _ in pairs),
            "not_ordered_by_the_records": sum(p in key and not (key[p][0] <= key[c][0] and key[p][1] < key[c][1]) for p, c in same),
            "not_below_its_core": sum((key[p][1] if p in key else level(p)) >= key[c][1] for p, c in pairs), "inserted_cores": len(lanes.inserted)}


def shape_plan(LD, SL, network, platform, orders=(("", {}),), late="NOLATE" not in os.environ):
    ""
    from mimarsinan.common.refusal import refusal_in_chain
    t = time.time(); out = {}
    try: census = LD.shape_census(network, platform)
    except Exception as e:
        if refusal_in_chain(e) is None: raise
        return {"refused": f"{type(e).__name__}: {e}"[:300]}
    spec = lambda s: (s.input_count, s.output_count, s.operand_axons, s.segment_id, s.latency_tag, s.bank_id, s.perceptron_index, s.residency_class_id, s.name, s.coalescing_group_id)
    out["census"] = {"softcores": len(census.softcores), "segments": census.segments, "host_segments": census.host_segments, "cells": census.as_mapped_cells,
                     "specs": sha([spec(s) for s in census.softcores]), "depth_specs": None if census.residency_softcores is None else sha([spec(s) for s in census.residency_softcores]),
                     "runs": sha(census.runs), "wires": sha((sorted(census.wire_census.pair_wires.items()), census.wire_census.input_wires, census.wire_census.on_wires)),
                     "lane_ops": sorted((census.lane_ops or {}).items()), "host_boundary": sha(census.host_boundary)}
    out["late_operands"] = late_operands(network, platform) if late else None
    for label, own in orders:
        own = platform if own is None else own; row = out[f"plan {label}".strip()] = {}; s = time.time()
        try: sch = LD.schedule_program(network, census, own, SL.program_facts, tiles=1)
        except Exception as e:
            if refusal_in_chain(e) is None: raise
            row["refused"] = f"{type(e).__name__}: {e}"[:300]; continue
        if sch.refusal is not None: row["refused"] = json.dumps(sch.refusal)[:300]; continue
        passes = sch.noc.pass_programs
        row.update(passes=len(passes), writing_passes=sum(not p.resident for p in passes), programs=sha(passes), placements=sha(sch.noc.pass_placements), schedule_census=sch.noc.schedule_census)
        out.setdefault("seconds", {})[label] = round(time.time() - s, 1)
    out.setdefault("seconds", {})["all"] = round(time.time() - t, 1); return out


def main():
    res = {"group": GROUP, "name": NAME, "worktree": os.environ["WT"]}; name, _, at = NAME.partition("@")
    if GROUP == "explore":
        sys.path.insert(0, PKG + "exploration"); import lib as L; import math
        if os.environ.get("DUMP_ROWS"): L.HERE = Path(os.environ["DUMP_ROWS"])
        try: case = L.Case(name, at); network = case.network
        except L.Refused as e: return {**res, "refused": str(e)[:300]}
        res["mapper"] = mapper_plans(network.mapper_repr)
        done = json.loads(Path(PKG + "schedule_order/compare/m1.json").read_text()).get(NAME)
        half = max(1, math.floor(0.5 * done)) if done else 256; res["cores"] = half
        try: orders = [("shared", case.platform(half, "shared"))] + ([] if name in L.LARGE else [("turn", case.platform(half, "turn"))])
        except Exception as e:
            from mimarsinan.common.refusal import refusal_in_chain
            if refusal_in_chain(e) is None: raise
            res["shape"] = {"refused": f"{type(e).__name__}: {e}"[:300]}; return res
        res["shape"] = shape_plan(L.LD, L.SL, network, case.platform(half), orders); return res
    if GROUP == "f4":
        sys.path[:0] = [os.environ["WT"] + "/scripts", os.environ["WT"] + "/tests", PKG + "throughput/f4"]; import lib as F
        b = F.Bench(name, int(at)); res["mapper"] = mapper_plans(b.network.mapper_repr); LD, SL = b.tc.LD, getattr(b.tc, "SL", None)
        import scaling_ladder as SLX
        orders = []
        for B in (1,) if name == "vgg" else (1, 16):
            for planner in ("layerwise", "exact"):
                f = Path(PKG + f"throughput/f4/out/run/rows/plan_{name}_{ {256: 'M', 576: 'L'}[int(at)] }_{B}.json"); keys = {}
                if f.exists(): keys = json.loads(f.read_text())["planners"][planner]["declaration"]
                orders.append((f"{planner} B{B}", b.tc.platform(b.row, declare=b.declare(B, keys))))
        res["shape"] = shape_plan(LD, SL or SLX, b.network, b.tc.platform(b.row, declare=b.declare(1)), orders); return res
    sys.path.insert(0, PKG + "classifier_deployments"); import lib as L; side = int(at)
    model, _ = L.load_network(name, side)
    if GROUP == "integer":
        platform = L.chip(L.CHIP, activation_bits=8, readout_law=dict(L.LAW), bias_resolution="law", weight_scale_rule="fractional")
        flow = L.quantized_flow(model, side, platform, 8)
    else: flow = L.convert(model, side); platform = L.chip(L.NEURRAM if GROUP == "neurram" else L.CHIP)
    network = L.ladder_network(name, flow, side); res["mapper"] = mapper_plans(network.mapper_repr)
    res["shape"] = shape_plan(L.LD, L.SL, network, platform, [("", None)]); return res


with contextlib.redirect_stdout(io.StringIO()): r = main()
import resource
r["wall_s"] = round(time.time() - T0, 1); r["peak_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
tmp = OUT.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); os.replace(tmp, OUT)
