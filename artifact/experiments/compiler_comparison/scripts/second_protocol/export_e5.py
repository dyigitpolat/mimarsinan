""
import sys, json, onnx, hashlib, math, numpy as np, onnxruntime as ort
W = "records/revision/published_compilers"; m, s = sys.argv[1], int(sys.argv[2]); stem = f"{W}/onnx/{m}_s{s}"
g = onnx.shape_inference.infer_shapes(onnx.load(stem + ".onnx")); sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.graph.value_info) + list(g.graph.input) + list(g.graph.output)}; k = p = 0
for n in g.graph.node:
    a = {q.name: q for q in n.attribute}
    if n.op_type != "MaxPool" or "ceil_mode" not in a or a["ceil_mode"].i != 1: continue
    i, o = sh[n.input[0]][2:], sh[n.output[0]][2:]; ker, st, pad = list(a["kernel_shape"].ints), list(a["strides"].ints), list(a["pads"].ints)
    for d in (0, 1): e = max(0, (o[d] - 1) * st[d] + ker[d] - i[d] - pad[d] - pad[d + 2]); pad[d + 2] += e; p += e > 0 and d == 0
    del a["pads"].ints[:]; a["pads"].ints.extend(pad); a["ceil_mode"].i = 0; k += 1
onnx.checker.check_model(g); out = stem + "_o5.onnx"; onnx.save(g, out); err = 0
for j in range(3):
    x = np.load(f"{W}/inputs/inputs_s{s}.npy", mmap_mode="r")[j:j + 1]; a, b = [ort.InferenceSession(f, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0].astype(float) for f in (stem + ".onnx", out)]; err = max(err, float(abs(a - b).max() / abs(b).max()))
r = json.load(open(stem + ".json")); r.update(file=out, sha256=hashlib.sha256(open(out, "rb").read()).hexdigest(), repairs=[f"E5 ({k} pools with ceil_mode=1, {p} with explicit end padding)"], opset="13, E5", rel_error_vs_unrepaired=err)
for n in r["nodes"]: n["ceil"] = 0
json.dump(r, open(stem + "_o5.json", "w"), indent=1); print(m, k, p, err)
