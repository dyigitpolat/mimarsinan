""
import collections, copy, glob, hashlib, json, os, sys, time
import numpy as np, torch, torchvision, onnx, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = "records/revision/published_compilers"
CMP = "/work/baselines/models/cmp"
KW = {"googlenet": {"aux_logits": False, "init_weights": True}, "inception_v3": {"aux_logits": False, "init_weights": True}}
name, side = sys.argv[1], int(sys.argv[2]); opset = int(sys.argv[3]) if len(sys.argv) > 3 else 13
torch.set_num_threads(1); torch.backends.mha.set_fastpath_enabled(False)
stem = f"{W}/onnx/{name}_s{side}" + ("" if opset == 13 else f"_o{opset}")
rec = {"member": name, "side": side, "opset": opset, "torch": torch.__version__, "torchvision": torchvision.__version__,
       "onnx": onnx.__version__, "onnxruntime": ort.__version__, "repairs": ["E2 (fused attention path off)"] if name.startswith(("vit", "swin", "maxvit")) else []}


def digest(state):
    h = hashlib.sha256()
    for k, v in state.items():
        if torch.is_tensor(v) and v.is_floating_point():
            t = v.detach().contiguous()
            for b in (k.encode(), str(t.dtype).encode(), str(tuple(t.shape)).encode(), t.numpy().tobytes()): h.update(b)
    return h.hexdigest()


def finish(status, **kw):
    rec.update(status=status, **kw); rec["wall_s"] = round(time.time() - T0, 1)
    json.dump(rec, open(stem + ".json", "w"), indent=1, sort_keys=True); print(name, side, opset, status, str(kw)[:200], flush=True); sys.exit(0)


T0 = time.time()
sf = sorted(glob.glob(f"{CMP}/{name}_s*.state.pt"))[0]; meta = json.load(open(sf.replace(".state.pt", ".meta.json")))
m = torchvision.models.get_model(name, weights=None, **KW.get(name, {})).eval()
m.load_state_dict(torch.load(sf, map_location="cpu", weights_only=True), strict=True)
rec.update(state_file=sf, digest=digest(m.state_dict()), census_digest=meta["witness_float32_digest"], params=sum(p.numel() for p in m.parameters()))
assert rec["digest"] == rec["census_digest"], "the weights differ from the census"
x = torch.from_numpy(np.load(f"{W}/inputs/inputs_s{side}.npy", mmap_mode="r")[:1].copy())
try:
    with torch.no_grad(): y = m(x).double().numpy()
except Exception as e:
    finish("undefined", error=f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
if name.startswith("vgg") and side == 32:
    fc = m.classifier[0]; n = torch.nn.Linear(512, fc.out_features)
    n.weight.data = fc.weight.data.double().view(-1, 512, 49).sum(2).float(); n.bias.data = fc.bias.data.clone()
    m.classifier[0] = n; m.avgpool = torch.nn.Identity(); rec["repairs"].append("E1 (first fully connected layer on 512 inputs)")
big = sum(v.numel() * v.element_size() for v in m.state_dict().values()) > 1.8e9; tmp = stem + ".staging"; os.makedirs(tmp, exist_ok=True)
try:
    with torch.no_grad():
        torch.onnx.export(m, (torch.zeros(1, 3, side, side),), tmp + "/m.onnx", dynamo=False, opset_version=opset,
                          input_names=["input"], output_names=["output"], do_constant_folding=True, external_data=big)
except Exception as e:
    finish("not exported", error=f"{type(e).__name__}: {str(e)[:400]}")
g = onnx.load(tmp + "/m.onnx"); inits = {t.name: t for t in g.graph.initializer}; keep = []; k = 0
for n in g.graph.node:
    if n.op_type == "Identity" and n.input[0] in inits:
        t = copy.deepcopy(inits[n.input[0]]); t.name = n.output[0]; g.graph.initializer.append(t); k += 1
    else: keep.append(n)
del g.graph.node[:]; g.graph.node.extend(keep)
out = stem + ".onnx"
if big: onnx.save_model(g, out, save_as_external_data=True, all_tensors_to_one_file=True, location=os.path.basename(out) + ".data", size_threshold=1024)
else: onnx.save(g, out)
import shutil; shutil.rmtree(tmp)
so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1; so.log_severity_level = 3
z = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0].astype(np.float64)
nodes = []
dims = {t.name: list(t.dims) for t in g.graph.initializer}
for n in g.graph.node:
    if n.op_type == "Constant": continue
    a = {q.name: q for q in n.attribute}
    nodes.append({"name": n.name, "op": n.op_type, "out": n.output[0], "in": list(n.input), "group": int(a["group"].i) if "group" in a else 1,
                  "ceil": int(a["ceil_mode"].i) if "ceil_mode" in a else 0, "w": dims.get(n.input[1]) if len(n.input) > 1 else None})
finish("exported", file=out, sha256=hashlib.sha256(open(out, "rb").read()).hexdigest(), external=big, identities=k,
       ops=dict(collections.Counter(n["op"] for n in nodes)), nodes=nodes, rel_error_vs_torch=float(abs(z - y).max() / abs(y).max()))
