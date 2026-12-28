""
import sys, json, onnx, hashlib, collections, numpy as np, onnxruntime as ort
from onnx import helper
W = "records/revision/published_compilers"; m, s = sys.argv[1], int(sys.argv[2]); stem = f"{W}/onnx/{m}_s{s}"
g = onnx.load(stem + ".onnx"); new = []; k = 0
for n in g.graph.node:
    a = {q.name: q for q in n.attribute}
    if n.op_type == "ReduceMean" and sorted(a["axes"].ints) == [2, 3] and ("keepdims" in a and a["keepdims"].i == 0):
        new += [helper.make_node("GlobalAveragePool", [n.input[0]], [n.output[0] + "_gap"], name=n.name + "_gap"),
                helper.make_node("Flatten", [n.output[0] + "_gap"], [n.output[0]], name=n.name + "_flat", axis=1)]; k += 1
    else: new.append(n)
assert k == 1; del g.graph.node[:]; g.graph.node.extend(new); onnx.checker.check_model(g); out = stem + "_o4.onnx"; onnx.save(g, out)
x = np.load(f"{W}/inputs/inputs_s{s}.npy", mmap_mode="r")[:1]
a, b = [ort.InferenceSession(f, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0].astype(float) for f in (stem + ".onnx", out)]
r = json.load(open(stem + ".json")); r.update(file=out, sha256=hashlib.sha256(open(out, "rb").read()).hexdigest(), repairs=["E4 (spatial ReduceMean as GlobalAveragePool)"], opset="13, E4",
    nodes=[{"name": n.name, "op": n.op_type, "out": n.output[0], "in": list(n.input), "ceil": 0} for n in g.graph.node], rel_error_vs_unrepaired=float(abs(a - b).max() / abs(b).max()))
r["ops"] = dict(collections.Counter(n["op"] for n in r["nodes"])); json.dump(r, open(stem + "_o4.json", "w"), indent=1); print(m, r["ops"], r["rel_error_vs_unrepaired"])
