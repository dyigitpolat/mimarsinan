""
import sys, json, subprocess, hashlib, gc, time, argparse, collections, warnings
import numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
gc.disable(); warnings.filterwarnings("ignore")
A = argparse.ArgumentParser(); A.add_argument("program"); A.add_argument("network"); A.add_argument("inputs"); A.add_argument("out"); A.add_argument("--first", type=int, default=0); A.add_argument("--images", type=int, default=50); A.add_argument("--smoke", action="store_true"); A = A.parse_args()
T0 = time.time(); say = lambda *a: print(f"{time.time() - T0:7.0f} s", *a, flush=True)
NAME = A.network.split("/")[-1][:-5]; N = A.images; F = A.first


raw = open(A.program, "rb").read()
if A.program.endswith(".zst"): raw = subprocess.run(["zstd", "-dc"], input=raw, capture_output=True, check=True).stdout
D = json.loads(raw); DIGEST = hashlib.sha256(raw).hexdigest(); del raw
nl, ag = D["node_list"], D["AG_info"]; NL = len(nl); size = [int(np.prod(n["output_dim"][:n["output_dim_num"]])) for n in nl]; index = {n["name"]: k for k, n in enumerate(nl)}
model = onnx.load(A.network); W = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}; ox = {n.output[0]: n for n in model.graph.node}; attr = lambda n: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for g in [onnx.shape_inference.infer_shapes(model, data_prop=True).graph] for v in list(g.value_info) + list(g.input) + list(g.output)}
WEIGHTED = [k for k, n in enumerate(nl) if n["operation"] in ("OP_CONV", "OP_FC")]; mat, bias = {}, {}
for k in WEIGHTED:
    n = ox[nl[k]["name"]]; w = W[n.input[1]].astype(np.float64); a = attr(n)
    if n.op_type == "Conv":
        g, (co, ci, h, q) = a.get("group", 1), w.shape
        if g == 1: mat[k] = w.transpose(0, 2, 3, 1).reshape(co, -1)
        else:
            m = np.zeros((co, h, q, ci * g))
            for c in range(co): b = c // (co // g); m[c, :, :, b * ci:(b + 1) * ci] = w[c].transpose(1, 2, 0)
            mat[k] = m.reshape(co, -1)
    else: assert n.op_type == "Gemm" and a.get("transB", 0) == 1 and a.get("alpha", 1.0) == a.get("beta", 1.0) == 1.0 and not a.get("transA", 0); mat[k] = w
    bias[k] = W[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(mat[k].shape[0])
PART = []
for a in ag:
    k = index[a["node_name"]]; m = np.ascontiguousarray(mat[k][:, a["height_start"]:a["height_end"] + 1]); nz = np.flatnonzero(m.any(1)); lo, hi = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 0)
    PART.append((k, m.shape[0], lo, hi, np.ascontiguousarray(m[lo:hi])) if hi - lo < 0.7 * m.shape[0] else (k, m.shape[0], 0, m.shape[0], m))
del mat
COPY, BIAS, LOAD, FILL, PRODUCT, ADD, ACT, STORE, SEND, RECV = range(10); ACTS = {"VRELU": 0, "VTANH": 1, "VSIGMOID": 2}
def act(kind, x): return np.maximum(x, 0) if kind == 0 else np.tanh(x) if kind == 1 else 1 / (1 + np.exp(-x))
prog, high, kinds, invalid = [], [], collections.Counter(), collections.Counter()
for core in D["instruction"]["core_list"]:
    p, top = [], 0
    for i in core or []:
        o = i["operation"]; kinds[o] += 1; e = i.get("element_num")
        for f in ("source_address", "source_1_address", "source_2_address", "destination_address"):
            if i.get(f, 0) < 0 and (o, f) not in (("LD", "source_address"), ("ST", "destination_address")): invalid[f"{o}, {f} {i[f]}"] += 1
        dst = i.get("destination_address", 0) + i.get("destination_offset", 0); src = i.get("source_address", 0) + i.get("source_offset", 0)
        if o == "LMV": t = (COPY, i["node_index"], src, dst, e)
        elif o == "LD" and i["stage"] == "BIAS": t = (BIAS, i["node_index"], dst, e)
        elif o == "LD": t = (LOAD, i["node_index"], -i["source_address"], i["source_offset"], dst, e)
        elif o == "LLDI": t = (FILL, i["node_index"], i["imm_value"], dst, e)
        elif o == "MVMUL": e = i["output_element_num"]; q = PART[i["source"]]; assert q[1] == e and q[4].shape[1] == i["input_element_num"]; t = (PRODUCT, q[0], i["source"], src, i["input_element_num"], dst, e)
        elif o == "VVADD": t = (ADD, i["node_index"], i["source_1_address"] + i["source_1_offset"], i["source_2_address"] + i["source_2_offset"], dst, e)
        elif o in ACTS: t = (ACT, ACTS[o], src, dst, e)
        elif o == "ST": assert -i["destination_address"] == i["node_index"]; t = (STORE, i["node_index"], src, i["destination_offset"], e); dst = 0
        elif o == "SEND": t = (SEND, i["comm_index"], i["source_address"], e); dst = 0
        elif o == "RECV": t = (RECV, i["comm_index"], dst, e)
        else: raise SystemExit(f"{NAME}: instruction without a defined meaning: {o}")
        p.append(t); top = max(top, dst + e, src + (e or 0) if o in ("LMV", "ST", "SEND") or o in ACTS else 0, src + i["input_element_num"] if o == "MVMUL" else 0, *(i[f"source_{q}_address"] + i[f"source_{q}_offset"] + e for q in (1, 2) if o == "VVADD"))
    prog.append(p); high.append(top)
del D
if invalid:
    json.dump({"network": NAME, "record": not A.smoke, "program_sha256": DIGEST, "executed": False, "reason": "instructions with a local address below zero", "these_instructions": dict(invalid), "instructions": dict(sorted(kinds.items()))}, open(A.out, "w"), indent=1); print(NAME, "not executable:", dict(invalid)); sys.exit(0)
STORED = sorted({t[1] for p in prog for t in p if t[0] == STORE}); LOADED = sorted({t[2] for p in prog for t in p if t[0] == LOAD}); final = [k for k, n in enumerate(nl) if k and not n.get("consumer_index")]; assert len(final) == 1; final = final[0]
CORES = [c for c, p in enumerate(prog) if p]; say(NAME, "layers", NL, "instructions", sum(kinds.values()), "largest local address", max(high))


def split():
    ""
    own = {c: np.full(high[c], -1, np.int16) for c in CORES}; lay = {c: [] for c in CORES}; pc = dict.fromkeys(CORES, 0); mail = {}; todo = list(CORES); foreign = 0
    while todo:
        nxt = []; moved = False
        for c in todo:
            p, w, k = prog[c], own[c], pc[c]; s = k
            while k < len(p):
                t = p[k]; o = t[0]; r = []
                if o == COPY: l = t[1]; r = [(t[2], t[4])]; b, e = t[3], t[4]
                elif o == BIAS: l, b, e = t[1:]
                elif o == LOAD: l = t[1]; b, e = t[4], t[5]
                elif o == FILL: l = t[1]; b, e = t[3], t[4]
                elif o == PRODUCT: l = t[1]; r = [(t[3], t[4])]; b, e = t[5], t[6]
                elif o == ADD: l = t[1]; r = [(t[2], t[5]), (t[3], t[5])]; b, e = t[4], t[5]
                elif o == ACT: l = int(w[t[2]]); r = [(t[2], t[4])]; b, e = t[3], t[4]
                elif o == STORE: l = t[1]; r = [(t[2], t[4])]; b, e = 0, 0
                elif o == SEND: l = int(w[t[2]]); r = [(t[2], t[3])]; mail[t[1]] = l; b, e = 0, 0
                else:
                    if t[1] not in mail: break
                    l = mail.pop(t[1]); b, e = t[2], t[3]
                for q, z in r: foreign += not (w[q:q + z] == l).all() or l < 0
                w[b:b + e] = l; lay[c].append(l); k += 1
            moved |= k > s; pc[c] = k
            if k < len(p): nxt.append(c)
        todo = nxt; assert moved or not todo, "the cores wait for each other"
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in CORES:
        for t, l in zip(prog[c], lay[c]): per[l][c].append(t)
    return per, foreign


def run(progs, read, store, K, one):
    ""
    M = {c: np.zeros((high[c], K)) for c in progs}; pc = dict.fromkeys(progs, 0); mail = {}; todo = list(progs)
    while todo:
        nxt = []; moved = False
        for c in todo:
            p, m, k = progs[c], M[c], pc[c]; s = k; n = len(p)
            while k < n:
                t = p[k]; o = t[0]
                if o == COPY: _, _, a, b, e = t; m[b:b + e] = m[a:a + e]
                elif o == LOAD: _, _, l, a, b, e = t; m[b:b + e] = read(l, a, e)
                elif o == PRODUCT:
                    _, _, q, a, e, b, f = t; _, _, lo, hi, w = PART[q]; x = m[a:a + e]; y = m[b:b + f]
                    r = (w @ x[:, 0])[:, None] if one and (x == x[:, :1]).all() else w @ x
                    if hi - lo < f: y[:] = 0; y[lo:hi] = r
                    else: y[:] = r
                elif o == ADD: _, _, a, a2, b, e = t; m[b:b + e] = m[a:a + e] + m[a2:a2 + e]
                elif o == ACT: _, q, a, b, e = t; m[b:b + e] = act(q, m[a:a + e])
                elif o == STORE: _, l, a, b, e = t; store(l, b, m[a:a + e])
                elif o == FILL: _, _, v, b, e = t; m[b:b + e] = v
                elif o == BIAS: _, l, b, e = t; m[b:b + e] = bias[l][:e, None]
                elif o == SEND: mail[t[1]] = m[t[2]:t[2] + t[3]].copy()
                else:
                    if t[1] not in mail: break
                    m[t[2]:t[2] + t[3]] = mail.pop(t[1])
                k += 1
            moved |= k > s; pc[c] = k
            if k < n: nxt.append(c)
        todo = nxt; assert moved or not todo, "the cores wait for each other"

LAST = WEIGHTED[-1]; X = np.load(A.inputs, mmap_mode="r")[F:F + N]; assert len(X) == N
hwc = lambda z: (z.transpose(0, 2, 3, 1) if z.ndim == 4 else z).reshape(len(z), -1).T.astype(np.float64)
def start(fill, K):
    ""
    rng = np.random.default_rng(7); return {k: np.zeros((size[k], K)) if fill == "zero" else np.repeat(rng.standard_normal((size[k], 1)), K, 1) for k in sorted((set(LOADED) | {final, LAST}) - {0})}
def alone(per, x, fill):
    ""
    K = x.shape[1]; G = {0: x, **start(fill, K)}; differ = set()
    for k in STORED:
        def store(l, b, v):
            assert l == k
            if k not in differ and not (v == v[:, :1]).all(): differ.add(k)
            if k in G: G[k][b:b + len(v)] = v
        run(per[k], lambda l, a, e: G[l][a:a + e], store, K, True)
    return G, differ
def repeated(x, fill):
    ""
    G = {0: x, **start(fill, x.shape[1])}
    for step in range(1, 2 * NL + 2):
        H = {k: (v.copy() if k in STORED else v) for k, v in G.items()}
        def store(l, b, v):
            if l in H: H[l][b:b + len(v)] = v
        run({c: prog[c] for c in CORES}, lambda l, a, e: G[l][a:a + e], store, x.shape[1], True); same = all(np.array_equal(G[k], H[k]) for k in G); G = H
        if same: return G, step
    raise SystemExit("the memory keeps changing")

def pool(x, n):
    a = attr(n); h, w, c, K = x.shape
    if n.op_type == "GlobalAveragePool": return x.mean((0, 1), keepdims=True)
    k, s, p = a["kernel_shape"], a.get("strides", [1, 1]), a.get("pads", [0] * 4); assert all(d == 1 for d in a.get("dilations", [1, 1])) and (not a.get("ceil_mode", 0) or all((v - q) % z == 0 for v, q, z in zip((h + p[0] + p[2], w + p[1] + p[3]), k, s)))
    mx = n.op_type == "MaxPool"; P = np.full((h + p[0] + p[2], w + p[1] + p[3], c, K), -np.inf if mx else 0.0); P[p[0]:p[0] + h, p[1]:p[1] + w] = x; C = np.zeros(P.shape[:2]); C[p[0]:p[0] + h, p[1]:p[1] + w] = 1
    if a.get("count_include_pad", 0): C[:] = 1
    oh, ow = (P.shape[0] - k[0]) // s[0] + 1, (P.shape[1] - k[1]) // s[1] + 1; R = None
    for i in range(k[0]):
        for j in range(k[1]):
            V = P[i:i + (oh - 1) * s[0] + 1:s[0], j:j + (ow - 1) * s[1] + 1:s[1]]; R = V.copy() if R is None else (np.maximum(R, V, out=R) if mx else np.add(R, V, out=R))
    if not mx: R /= sum(C[i:i + (oh - 1) * s[0] + 1:s[0], j:j + (ow - 1) * s[1] + 1:s[1]] for i in range(k[0]) for j in range(k[1]))[:, :, None, None]
    return R

def ours(k, G):
    ""
    n = ox[nl[k]["name"]]; K = G[nl[k]["provider_index"][0]].shape[1]; src = []
    for q in nl[k]["provider_index"]: d = nl[q]["output_dim"]; src.append(G[q].reshape((d[2], d[3], d[1], K) if nl[q]["output_dim_num"] == 4 else (d[1], K)))
    o = n.op_type
    if o in ("MaxPool", "AveragePool", "GlobalAveragePool"): r = pool(src[0], n)
    elif o == "Add": r = src[0] + src[1]
    elif o == "Mul": r = src[0] * src[1]
    elif o == "Relu": r = np.maximum(src[0], 0)
    elif o == "Clip": a = attr(n); lo, hi = (a.get("min"), a.get("max")) if len(n.input) == 1 else (float(W[n.input[1]]), float(W[n.input[2]])); r = np.clip(src[0], lo, hi)
    elif o == "Concat": assert attr(n)["axis"] == 1; r = np.concatenate(src, 2)
    elif o == "Flatten": r = src[0].transpose(2, 0, 1, 3) if src[0].ndim == 4 else src[0]
    else: raise SystemExit(f"{NAME}: no code for {o}")
    r = r.reshape(-1, K); assert len(r) == size[k], (nl[k]["name"], r.shape, size[k]); return r, o

users = collections.defaultdict(set)
for k, n in enumerate(nl):
    if k in STORED: continue
    for q in n.get("provider_index") or []: users[q].add(k)
for p in prog:
    for t in p:
        if t[0] == LOAD: users[t[2]].add(t[1])
def completed(per, x, ref, replace, wrong):
    ""
    K = x.shape[1]; G = {0: x}; done = collections.Counter(); worst = 0.0
    for k in range(1, NL):
        assert all(q < k for q in nl[k]["provider_index"])
        if k in STORED:
            R = np.full((size[k], K), np.nan)
            def store(l, b, v): assert l == k; R[b:b + len(v)] = v
            run(per[k], lambda l, a, e: G[l][a:a + e], store, K, False); assert not np.isnan(R[:, 0]).any(); G[k] = R
        else: G[k], o = ours(k, G); done[o] += 1
        if replace:
            d = np.abs(G[k] - ref[k]); m = np.maximum(np.abs(ref[k]).max(0), 1e-300); e = float((d.max(0) / m).max())
            if e > 1e-4 and k in STORED: w = wrong.setdefault(nl[k]["name"], [0, 0, 0.0]); w[0] += int((d > 1e-4 * m).sum()); w[2] = max(w[2], e); G[k] = ref[k].astype(np.float64)
            else: worst = max(worst, e)
        for q in [q for q in G if q != k and q != final and not any(u > k for u in users[q])]: del G[q]
    return G[final], done, worst


m = onnx.ModelProto(); m.CopyFrom(model); have = {o.name for o in m.graph.output}; m.graph.output.extend([onnx.ValueInfoProto(name=n["name"]) for n in nl[1:] if n["name"] not in have])
so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1; so.log_severity_level = 3; ses = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"]); outs = [o.name for o in ses.get_outputs()]; inp = model.graph.input[0].name; del m
def fused(k, v): return act(nl[k]["act_type"], v) if nl[k].get("with_act") == 1 else v
def reference():
    ""
    K = N; R = [None] + [np.zeros((size[k], K), np.float32) for k in range(1, NL)]
    for j in range(K):
        r = dict(zip(outs, ses.run(None, {inp: X[j:j + 1]})))
        for k in range(1, NL): v = r[nl[k]["name"]]; R[k][:, j] = fused(k, (v.transpose(0, 2, 3, 1) if v.ndim == 4 else v).reshape(-1))
    return R

per, foreign = split(); say("reads of a local value of another layer:", foreign)
rec = {"network": NAME, "record": not A.smoke, "program_sha256": DIGEST, "executed": True, "images": N, "instructions": dict(sorted(kinds.items())), "layers_with_weights": len(WEIGHTED), "layers_whose_result_is_stored": len(STORED), "layers_without_an_instruction": dict(collections.Counter(ox[nl[k]["name"]].op_type for k in range(1, NL) if k not in STORED)),
       "network_output": {"name": nl[final]["name"], "operator": ox[nl[final]["name"]].op_type, "stored_by_the_program": final in STORED}, "last_layer_with_weights": {"name": nl[LAST]["name"], "values": size[LAST]}, "reads_of_a_local_value_of_another_layer": foreign}
sha = lambda S: [hashlib.sha256(bytes(c)).hexdigest() for c in np.ascontiguousarray(S.T).view(np.uint8)]
if foreign: rec.update(executed=False, reason="a layer uses local values of another layer"); json.dump(rec, open(A.out, "w"), indent=1); sys.exit(0)
x = hwc(np.asarray(X)); ref = reference(); REF = ref[final].astype(np.float64); say("reference"); M = np.abs(REF).max(0); differ = set(); per_image = [{"image": F + j} for j in range(N)]; rec["repeated_program_gives_the_same_memory"] = {}
def put(name, values):
    for q, v in zip(per_image, values): q[name] = v
for f in ("zero", "random"):
    G, d = alone(per, x, f); differ |= d
    if final in STORED: put(f"scores_memory_{f}", sha(G[final]))
    put(f"last_stored_layer_memory_{f}", sha(G[LAST])); del G; say("program alone, memory", f)
    if F == 0: G, _ = alone(per, x[:, :2], f); H, st = repeated(x[:, :2], f); rec["repeated_program_gives_the_same_memory"][f] = {"runs": st, "same_bits": all(np.array_equal(G[k], H[k]) for k in G)}; del G, H; say("repeated", st)
rec["layers_whose_result_differs_between_images"] = [nl[k]["name"] for k in sorted(differ)]; put("reference_scores", sha(ref[final])); put("reference_decision", REF.argmax(0).tolist()); rec["largest_spread_of_the_reference_scores"] = float(np.ptp(REF, 1).max() / np.abs(REF).max())
wrong = {}
for name, replace in (("completed", True), ("completed_as_emitted", False)):
    y, done, worst = completed(per, x, ref, replace, wrong); put(name + "_relative_error", (np.abs(y - REF).max(0) / M).tolist()); put(name + "_decision", y.argmax(0).tolist()); put(name + "_scores", sha(y)); say(name)
    if replace: rec["omitted_operators_computed_by_our_code"] = {"operators": dict(done), "layers_taken_from_the_reference": {n: {"wrong_values": w[0], "of": size[index[n]] * N, "largest_relative_error": w[2]} for n, w in wrong.items()}, "largest_relative_error_of_any_other_layer": worst}
rec["per_image"] = per_image; json.dump(rec, open(A.out, "w"), indent=1); say("done")
