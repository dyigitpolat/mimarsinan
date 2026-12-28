""
import sys, os, json, time, gc, io, contextlib, importlib.util, resource
import numpy as np, onnx, onnxruntime as ort
gc.disable(); run, stem = sys.argv[1], sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 25; N = int(os.environ.get("NIN", 200))
W = "records/revision/published_compilers"; VP = "/work/baselines/pimcomp/src/verification/verification.py"; model = f"{W}/onnx/{stem}.onnx"
side = int(stem.split("_s")[-1].split("_")[0]); X = np.load(f"{W}/inputs/inputs_s{side}.npy", mmap_mode="r")[:N]; t0 = time.time(); rec = {"stem": stem, "run": run, "inputs": N, "batch": B}
spec = importlib.util.spec_from_file_location("pimcomp_verification", VP); vm = importlib.util.module_from_spec(spec); spec.loader.exec_module(vm)
real = vm.np; os.makedirs(run + "/verif", exist_ok=True); os.chdir(run + "/verif"); quiet = lambda: contextlib.redirect_stdout(io.StringIO())
with quiet():
    v = vm.Verification(model, "element"); v.load_weight(); v.load_compilation()
rec["load_s"] = round(time.time() - t0, 1); nl = v.FinalInfo["node_list"]; mo = v.max_output_element_num
st = {i["node_index"] for c in v.FinalInfo["instruction"]["core_list"] for i in (c or []) if i["operation"] == "ST"}
assert len(st) == 1, f"the program writes back {sorted(st)}"
out = st.pop(); rec["output_slot"] = [out, nl[out]["operation"], nl[out]["name"]]

g = onnx.load(model); nodes = [n for n in nl if n["operation"] in ("OP_CONV", "OP_FC")]; have = {o.name for o in g.graph.output}
g.graph.output.extend([onnx.ValueInfoProto(name=n["name"]) for n in nodes if n["name"] not in have]); so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1; so.log_severity_level = 3
if os.path.exists(model + ".data"): p = f"{run}/verif/ref.onnx"; onnx.save_model(g, p, save_as_external_data=True, location="ref.data"); sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
else: sess = ort.InferenceSession(g.SerializeToString(), so, providers=["CPUExecutionProvider"])
names = [o.name for o in sess.get_outputs()]


def reset(mem):
    v.visited_single = real.zeros((1000000), dtype=real.int16); v.comm_index_2_index_in_core = {}; v.comm_index_2_core_index = {}
    v.inst_num_traversal = real.zeros((v.core_num), dtype=real.int16); v.CoreMemory = mem


def rel(a, b):
    d = abs(a - b).max(axis=0); r = abs(b).max(axis=0); return real.where(r > 0, d / real.where(r > 0, r, 1), d)


def slot(k): return v.CoreMemory.global_memory[k * mo:k * mo + v.node_name_2_output_element_num[nl[k]["name"]]]


single = []
for i in range(2):
    reset(vm.Memory(v.core_num)); v.nn_input = X[i:i + 1].transpose((0, 2, 3, 1)).flatten(); t = time.time()
    with quiet(): v.simulation()
    single.append((slot(out).copy(), [slot(n["new_node_index"]).copy() for n in nodes]))
rec["single_s"] = round(time.time() - t, 2)
cache = {}


class NP:
    def __getattr__(self, k): return getattr(real, k)
    def matmul(self, x, w):
        k = (w.ctypes.data, w.shape); m = cache.get(k)
        if m is None: m = cache[k] = real.ascontiguousarray(w.T, dtype=real.float64)
        return m @ x


class Mem: pass


vm.np = NP()
for b in set(v.OutputToBiasDict.values()): v.OriginalWeightDict[b] = v.OriginalWeightDict[b].reshape(-1, 1)
err, inner, same, k3, spread, worst = [], [], [], [], [], {}
for s in range(0, N, B):
    x = X[s:s + B]; b = len(x); m = Mem(); m.core_num = v.core_num; m.local_memory = real.zeros((v.core_num, 262144 * 4, b)); m.global_memory = real.zeros((len(nl) * mo, b)); reset(m)
    v.nn_input = x.transpose((0, 2, 3, 1)).reshape(b, -1).T; t = time.time()
    with quiet(): v.simulation()
    rec["batch_s"] = round(time.time() - t, 2); r = [dict(zip(names, sess.run(None, {"input": x[j:j + 1]}))) for j in range(b)]
    want = real.stack([q["output"].reshape(-1) for q in r], 1).astype(real.float64); got = slot(out); assert got.shape == want.shape, (got.shape, want.shape)
    err += rel(got, want).tolist(); same += (got.argmax(0) == want.argmax(0)).tolist(); spread.append(want); e = real.zeros(b)
    for q, n in enumerate(nodes):
        a = real.stack([(z[n["name"]].transpose(0, 2, 3, 1) if z[n["name"]].ndim == 4 else z[n["name"]]).reshape(-1) for z in r], 1).astype(real.float64)
        if n["with_act"] == 1: a = real.maximum(a, 0)
        c = rel(slot(n["new_node_index"]), a); e = real.maximum(e, c); worst[n["name"]] = max(worst.get(n["name"], 0.0), float(c.max()))
        if s == 0: k3 += [float(rel(slot(n["new_node_index"])[:, [i]], single[i][1][q][:, None])[0]) for i in range(2)]
    if s == 0: k3 += [float(rel(got[:, [i]], single[i][0][:, None])[0]) for i in range(2)]
    inner += e.tolist()
w = real.concatenate(spread, 1)
rec.update(output_rel_error=err, inner_rel_error=inner, same_decision=int(sum(same)), max_output_rel_error=max(err), max_inner_rel_error=max(inner), within_1e5=int(sum(q <= 1e-5 for q in err)), k3_batch_vs_single=max(k3), compared_nodes=len(nodes),
           worst_nodes=sorted(worst.items(), key=lambda t: -t[1])[:3], reference_spread_over_inputs=float((w.std(1).max()) / abs(w).max()), distinct_decisions=len(set(w.argmax(0).tolist())), wall_s=round(time.time() - t0, 1), peak_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))
json.dump(rec, open(run + ("/replay.json" if N == 200 else f"/replay_n{N}.json"), "w"), indent=1); print(stem, "within 1e-5:", rec["within_1e5"], "of", N, "max", "%.2g" % max(err), "inner %.2g" % max(inner), "K3 %.1g" % rec["k3_batch_vs_single"], "spread %.2g" % rec["reference_spread_over_inputs"], "decisions", rec["distinct_decisions"], "load", rec["load_s"], "single", rec["single_s"], "batch", rec["batch_s"], "wall", rec["wall_s"], "peak", rec["peak_gib"])
