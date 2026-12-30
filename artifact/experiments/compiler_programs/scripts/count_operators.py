""
import sys, json, subprocess, collections, math
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto
POOL = ("MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool"); LISTED = {"Conv", "Gemm", "Add", "Concat", "Relu", "Flatten", *POOL}

def network(path):
    m = onnx.shape_inference.infer_shapes(onnx.load(path), data_prop=True); g = m.graph; opset = next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input) + list(g.output)}; return g, sh, opset

def poolings(g, sh, opset):
    r = []; rng = np.random.default_rng(1)
    for n in g.node:
        if n.op_type not in POOL: continue
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}; i, o = sh[n.input[0]], sh[n.output[0]]
        if n.op_type.startswith("Global"): rule = i[2:] == [1, 1]
        else:
            k, s, p = a["kernel_shape"], a.get("strides", [1, 1]), a.get("pads", [0] * 4)
            one = lambda d: i[2 + d] == o[2 + d] and all(sum(0 <= q * s[d] - p[d] + z < i[2 + d] for z in range(k[d])) == 1 for q in range(o[2 + d]))
            rule = one(0) and one(1) and (n.op_type == "MaxPool" or all(v == 1 for v in k) or not a.get("count_include_pad", 0))
        q = onnx.NodeProto(); q.CopyFrom(n); del q.input[:], q.output[:]; q.input.append("x"); q.output.append("y"); x = rng.standard_normal([1] + i[1:]).astype(np.float32)
        m = helper.make_model(helper.make_graph([q], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)], [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)]), opset_imports=[helper.make_opsetid("", opset)]); m.ir_version = 9
        so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 1; y = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        test = y.shape == x.shape and y.tobytes() == x.tobytes(); assert test == bool(rule), (n.name, rule, test)
        r.append({"name": n.name, "operator": n.op_type, "input": i[1:], "output": o[1:], "kernel": a.get("kernel_shape"), "nothing_to_compute": bool(rule)})
    return r

def summary(om, pools, omitted_names):
    nothing = {p["name"] for p in pools if p["nothing_to_compute"]}; assert all(p["name"] in omitted_names for p in pools)
    return {"omitted_with_something_to_compute": om, "poolings_with_nothing_to_compute": len(nothing), "poolings": pools}

out = {}
L = json.load(open(sys.argv[1]))
for prog, net in L["PIMCOMP-NN, default mode"]:
    raw = subprocess.run(["zstd", "-dc", prog], capture_output=True, check=True).stdout if prog.endswith(".zst") else open(prog, "rb").read(); d = json.loads(raw); nl = d["node_list"]; g, sh, ops = network(net); by = {n.output[0]: n for n in g.node}
    stores = {-i["destination_address"] for c in d["instruction"]["core_list"] for i in c or [] if i["operation"] == "ST"}; named = collections.Counter(i["node_index"] for c in d["instruction"]["core_list"] for i in c or [] if i["operation"] not in ("SEND", "RECV") and not i["operation"].startswith(("VRELU", "VTANH", "VSIG")))
    miss = [by[n["name"]] for k, n in enumerate(nl) if k and k not in stores]; assert not any(named[k] for k, n in enumerate(nl) if k and k not in stores)
    kinds = collections.Counter("Pooling" if n.op_type in POOL else n.op_type for n in miss if n.op_type != "Flatten"); p = poolings(g, sh, ops); r = summary({}, p, {n.name for n in miss}); kinds["Pooling"] -= r["poolings_with_nothing_to_compute"]; r["omitted_with_something_to_compute"] = dict(+kinds)

    fused = sum(n.get("with_act") == 1 for n in nl); name = net.split("/")[-1][:-5]
    out.setdefault("PIMCOMP-NN, default mode", {})[name] = {"only_listed_operators": {n.op_type for n in g.node if n.op_type != "Constant"} <= LISTED and not name.endswith("_o4"), "activations_computed_in_a_layer_with_weights": fused, **r}; print(name, r["omitted_with_something_to_compute"], r["poolings_with_nothing_to_compute"], flush=True)
for trace, net in L["CIMFlow"]:
    d = json.load(open(trace)); g, sh, ops = network(net); by = {n.output[0]: n for n in g.node}; name = net.split("/")[-1][:-5]
    funct = {v[0] for c in d["cores"] for v in c["vector_kinds"]}; layers = {s["layer"].split("_Conv_part")[0] for c in d["cores"] for s in c["segments"] if s["op"] == "read" and s["attr"]["tensor_type"] == "weight"}; fc = [n for n in g.node if n.op_type == "Gemm"]
    assert funct <= {"vector add", "quantize", "set"} and not any(n.name in layers for n in fc)
    loose = [n for n in g.node if n.op_type == "Relu" and by[n.input[0]].op_type != "Conv"]; p = poolings(g, sh, ops); r = summary({}, p, {q["name"] for q in p})
    r["omitted_with_something_to_compute"] = {k: v for k, v in (("Gemm", len(fc)), ("Pooling", len(p) - r["poolings_with_nothing_to_compute"]), ("Relu", len(loose)), ("BatchNormalization", sum(n.op_type == "BatchNormalization" for n in g.node))) if v}
    out.setdefault("CIMFlow", {})[name] = {"activations_that_the_quantization_of_a_convolution_can_compute": sum(n.op_type == "Relu" for n in g.node) - len(loose), "residual_additions": sum(n.op_type == "Add" for n in g.node), **r}; print(name, r["omitted_with_something_to_compute"], r["poolings_with_nothing_to_compute"], flush=True)
def total(rows): c = sum((collections.Counter(r["omitted_with_something_to_compute"]) for r in rows), collections.Counter()); return {"programs": len(rows), "omitted_with_something_to_compute": dict(c), "sum": sum(c.values()), "poolings_with_nothing_to_compute": sum(r["poolings_with_nothing_to_compute"] for r in rows), "programs_that_omit_an_operator_with_something_to_compute": sum(bool(r["omitted_with_something_to_compute"]) for r in rows)}
P = list(out["PIMCOMP-NN, default mode"].values())
json.dump({"rule_for_a_pooling_with_nothing_to_compute": "its output has the size of its input, and each output depends on one input value and equals it. Tested by running each pooling alone on random values.", "totals": {"PIMCOMP-NN, default mode, networks with listed operators only": total([r for r in P if r["only_listed_operators"]]), "PIMCOMP-NN, default mode, all programs": total(P), "CIMFlow": total(list(out["CIMFlow"].values()))}, "programs": out}, open(sys.argv[2], "w"), indent=1)
print(json.dumps(json.load(open(sys.argv[2]))["totals"], indent=1))
