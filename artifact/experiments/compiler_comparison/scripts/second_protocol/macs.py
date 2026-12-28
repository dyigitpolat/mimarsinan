""
import json, onnx, glob, os
W = "records/revision/published_compilers"; out = {}
for f in sorted(glob.glob(W + "/runs/cim/*_s32__c64/count.json")):
    s = os.path.basename(os.path.dirname(f)).split("__")[0]; g = onnx.shape_inference.infer_shapes(onnx.load(f"{W}/onnx/{s}.onnx")).graph; sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.output)}; w = {t.name: list(t.dims) for t in g.initializer}; c = q = 0
    for n in g.node:
        if n.op_type == "Conv": d = w[n.input[1]]; o = sh[n.output[0]]; c += d[0] * d[1] * d[2] * d[3] * o[2] * o[3]
        if n.op_type == "Gemm": d = w[n.input[1]]; q += d[0] * d[1]
    out[s] = {"convolution": c, "fully_connected": q, "convolution_share": c / (c + q)}
json.dump(out, open(W + "/runs/macs.json", "w"), indent=1); print({k: round(v["convolution_share"], 3) for k, v in out.items()})
