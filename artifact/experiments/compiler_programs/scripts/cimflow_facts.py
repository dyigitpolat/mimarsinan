""
import sys, json, collections, math, onnx
P = math.prod; L = json.load(open(sys.argv[1])); B = 8

def network(path, side=None):
    m = onnx.load(path)
    if side:
        for i in (2, 3): m.graph.input[0].type.tensor_type.shape.dim[i].dim_value = side
    g = onnx.shape_inference.infer_shapes(m, data_prop=True).graph; sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input) + list(g.output)}
    return g, sh, {t.name: list(t.dims) for t in g.initializer}, {n.output[0]: n for n in g.node}

def facts(trace, g, sh, W, prod, layers=False):
    d = json.load(open(trace)); vec, load, leave, adds, ops, last = collections.Counter(), {}, collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), collections.Counter(); tasks = unexplained = 0; scalar = set(); whole = lambda l: l.split("_Conv_part")[0]
    for c in d["cores"]:
        for f, b1, b2, o, v in c["vector_kinds"]: vec[f"{f}, {b1}-bit operands"] += v
        scalar |= set(c["scalar_memory"])
        for s in c["segments"]:
            a, l, o = s["attr"], s["layer"], s["ops"]
            if s["op"] == "read" and a["tensor_type"] == "weight": load[(l, s["copy"])] = load.get((l, s["copy"]), 0) + o["bytes global_memory to macro"]
            elif s["op"] == "conv":
                ops[l].update({k: v for k, v in o.items() if not k.startswith("bytes")}); tasks += 1; q, n, z, cp = (o.get(k, 0) for k in ("quantize", "vector add", "set", "copy cim_output_reg to output_memory")); direct = any(k.startswith("vector add <- cim_output_reg") for k in s["reads"])
                unexplained += not ((z == q and o.get("vector add, elements", 0) == o.get("bytes cim_output_reg to output_memory", 0) // 4 and not direct) if z else (cp == q and (n == 0 or direct)))
            elif s["op"] == "add": assert set(o) == {"vector add", "vector add, elements"}; adds[l][(o["vector add, elements"], P(a["shape"]))] += 1
            else:
                assert not any(k.startswith(("vector", "quantize", "set", "matrix")) for k in o)
                if s["op"] == "write": leave[(l, "global memory")] += P(a["shape"]); last[(s["stage"], l)] += P(a["shape"])
                if s["op"] == "send" and "_btw_clusters_" in a["name"]: leave[(l, "other cores")] += s["send"][2]
    conv, fc = [n for n in g.node if n.op_type == "Conv"], [n for n in g.node if n.op_type == "Gemm"]; copies = collections.defaultdict(set); [copies[l].add(v) for (l, _), v in load.items()]; assert all(len(v) == 1 for v in copies.values()); full = collections.Counter()
    for l, v in copies.items(): full[whole(l)] += next(iter(v))
    need, st = set(), [fc[0].input[0]]
    while st:
        n = prod.get(st.pop())
        if n is not None: need.add(n.name) if n.op_type == "Conv" else st.extend(n.input)
    direct = whole_map = 0
    for n in g.node:
        if n.op_type not in ("MaxPool", "AveragePool", "GlobalAveragePool") or sh[n.input[0]][2:] == [1, 1]: continue
        s = prod[n.input[0]]
        while s.op_type in ("Relu", "BatchNormalization"): s = prod[s.input[0]]
        if s.op_type == "Conv": v = [x // B for (l, _), x in leave.items() if l == s.name]; direct += 1; whole_map += bool(v) and all(x % P(sh[s.output[0]][1:]) == 0 for x in v)
    macs = sum(P(W[n.input[1]]) * P(sh[n.output[0]][2:]) for n in conv); fm = sum(P(W[n.input[1]]) for n in fc); stage = max(s for s, _ in last)
    r = {"vector_functions": dict(sorted(vec.items())), "scalar_code_touches": sorted(scalar), "convolution_tasks": tasks, "convolution_tasks_with_an_unexplained_addition": unexplained, "convolution_weights": sum(P(W[n.input[1]]) for n in conv), "convolution_weights_loaded": sum(full[n.name] for n in conv), "fully_connected_layers": len(fc), "fully_connected_weights": fm, "fully_connected_weights_loaded": sum(full[n.name] for n in fc),
         "operation_count_that_the_compiler_reports": d["metadata"]["op_count"], "operations_of_convolutions_and_fully_connected_layers": 2 * B * (macs + fm), "operations_of_the_convolutions": 2 * B * macs, "poolings_after_a_convolution": direct, "of_these_the_whole_map_leaves_the_convolution": whole_map, "values_stored_last_per_image": {l: v // B for (s, l), v in last.items() if s == stage and whole(l) in need}, "class_scores_of_the_network": P(sh[g.output[0].name][1:])}
    if layers: r["layers"] = rows(g, sh, W, prod, ops, copies, leave, adds)
    return r

def rows(g, sh, W, prod, ops, copies, leave, adds):
    R = []
    for n in g.node:
        o = n.op_type; s = prod.get(n.input[0]); r = {"operator": n.name, "type": o, "output": sh[n.output[0]][1:]}
        if o == "Conv": x = ops[n.name]; r.update(weights=P(W[n.input[1]]), weights_loaded=sum(copies[n.name]), instructions_per_image={k: v / B for k, v in x.items() if k in ("matrix-vector product", "vector add", "quantize")}, values_that_leave_per_image={k: v / B for (l, k), v in leave.items() if l == n.name}, result="computed")
        elif o == "Relu": r.update(result="computed in the quantization of the convolution" if s.op_type == "Conv" else "not computed")
        elif o == "Add": l = next(prod[i].name for i in n.input if prod[i].op_type == "Conv" and prod[i].name in adds); r.update(instructions_per_image=sum(adds[l].values()) / B, sums_computed_per_image=sum(min(a, b) * v for (a, b), v in adds[l].items()) / B, sums_needed_per_image=P(sh[n.output[0]][1:]), result="computed for a part of the values, without a clamp")
        elif o in ("MaxPool", "AveragePool", "GlobalAveragePool"): r.update(input=sh[n.input[0]][1:], result="nothing to compute" if sh[n.input[0]][2:] == [1, 1] else "not computed")
        elif o == "Gemm": r.update(weights=P(W[n.input[1]]), weights_loaded=sum(copies.get(n.name, [0])), result="not computed")
        elif o == "Flatten": r.update(result="nothing to compute")
        R.append(r)
    return R

def groups(R):
    c = [r for r in R if r["type"] == "Conv"]; a = [r for r in R if r["type"] == "Add"]; f = [r for r in R if r["type"] == "Gemm"]; S = lambda L, k: sum(r["instructions_per_image"].get(k, 0) for r in L); G = lambda L: {"count": len(L), "weights": sum(r["weights"] for r in L), "weights_loaded": sum(r["weights_loaded"] for r in L), "matrix_vector_products": S(L, "matrix-vector product"), "additions_of_partial_sums": S(L, "vector add"), "quantizations": S(L, "quantize")}
    return {"first_convolution": {**G(c[:1]), "output": c[0]["output"], "values_that_leave": c[0]["values_that_leave_per_image"]}, "other_convolutions": G(c[1:]), "activations_after_a_convolution": sum(r["type"] == "Relu" and r["result"] != "not computed" for r in R), "activations_not_computed": sum(r["type"] == "Relu" and r["result"] == "not computed" for r in R),
            "residual_additions": {"count": len(a), "instructions": sum(r["instructions_per_image"] for r in a), "sums_computed": sum(r["sums_computed_per_image"] for r in a), "sums_needed": sum(r["sums_needed_per_image"] for r in a)}, "poolings": [{k: r[k] for k in ("type", "input", "output", "result")} for r in R if "Pool" in r["type"]], "fully_connected_layer": {"weights": f[0]["weights"], "weights_loaded": f[0]["weights_loaded"], "output": f[0]["output"]}}

out = {"programs": {}, "other_input_sides": {}}
for t, n in L["programs"]:
    name = n.split("/")[-1][:-5]; out["programs"][name] = facts(t, *network(n), layers=name == "resnet18_s32"); print(name, flush=True)
R = list(out["programs"].values()); T = lambda k: sum(r[k] for r in R)
out["trace_of_resnet18_per_image"] = {"input_side": 32, **groups(out["programs"]["resnet18_s32"]["layers"]), "values_stored_last": sum(out["programs"]["resnet18_s32"]["values_stored_last_per_image"].values())}
out["totals"] = {"programs": len(R), "vector_functions": sorted({k for r in R for k in r["vector_functions"]}), "convolution_tasks": T("convolution_tasks"), "convolution_tasks_with_an_unexplained_addition": T("convolution_tasks_with_an_unexplained_addition"), "programs_that_load_all_convolution_weights": sum(r["convolution_weights"] == r["convolution_weights_loaded"] for r in R), "fully_connected_layers": T("fully_connected_layers"), "programs_that_load_a_weight_of_a_fully_connected_layer": sum(r["fully_connected_weights_loaded"] > 0 for r in R),
                 "programs_whose_reported_operation_count_includes_the_fully_connected_layers": sum(r["operation_count_that_the_compiler_reports"] == r["operations_of_convolutions_and_fully_connected_layers"] for r in R), "poolings_after_a_convolution": T("poolings_after_a_convolution"), "of_these_the_whole_map_leaves_the_convolution": T("of_these_the_whole_map_leaves_the_convolution")}
for t, n, side, chip in L["other_input_sides"]: name = n.split("/")[-1][:-5]; out["other_input_sides"][f"{name}, side {side}, {chip}"] = facts(t, *network(n, side)); print(name, side, flush=True)
out["outcomes_at_other_input_sides"] = json.load(open(L["outcomes_at_other_input_sides"])); out["instructions_in_the_functional_simulator"] = json.load(open(L["functional_simulator"]))
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out["totals"], indent=1)); print(json.dumps(out["trace_of_resnet18_per_image"], indent=1))
