""
import collections, glob, hashlib, json, os, re, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sets import *; from pim_class import classify, LADDER, rd
W = "records/revision/published_compilers"; PY = "/work/baselines/venv/bin/python"; TOL = 1e-5
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
paths = J(W + "/runs/paths.json"); names = J(W + "/runs/model_names.json")
LISTED = {"OP_CONV": "convolution", "OP_FC": "fully connected", "OP_POOL": "pool", "OP_ELTWISE": "addition", "OP_CONCAT": "concatenation", "OP_RELU": "separate ReLU"}
UNLISTED = {"OP_BN": "BatchNorm", "OP_CLIP": "Clip", "OP_SIGMOID": "Sigmoid", "OP_TANH": "Tanh", "OP_MATMUL": "MatMul", "OP_SOFTMAX": "Softmax", "OP_LRN": "LRN", "OP_SHUFFLE": "Shuffle"}
ACT = {0: "VRELU", 1: "VTANH", 2: "VSIGMOID"}


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def again(z):
    ""
    r = z.split("/output/")[0]; t = f"{W}/runs/recount/{r[len(W) + 6:].replace('/', '__')}"; os.makedirs(t + "/output", exist_ok=True)
    subprocess.run(["zstd", "-q", "-d", "-f", z, "-o", t + "/output/VerificationInfo.json"], check=True); subprocess.run([PY, "-B", f"{W}/scripts/pim_count.py", t], check=True, stdout=subprocess.DEVNULL)
    same = open(t + "/count.json").read() == open(r + "/count.json").read(); shutil.rmtree(t); return r[len(W) + 1:], same


def recount():
    from multiprocessing.pool import ThreadPool
    L = sorted(glob.glob(f"{W}/runs/pim*/*/output/VerificationInfo.json.zst"), key=lambda p: -os.path.getsize(p)); old = {} if "--all" in sys.argv else {k: v for k, v in ((J(W + "/runs/recount.json") or {}).get("equal_programs") or {}).items() if v == sha(f"{W}/{k}/count.json")}
    L = [p for p in L if p.split("/output/")[0][len(W) + 1:] not in old]; q = dict(ThreadPool(int(os.environ.get("RECOUNT_JOBS", 6))).imap_unordered(again, L)); q.update({k: True for k in old}); n = 0
    for r in sorted(glob.glob(f"{W}/runs/cim/*")):
        if os.path.exists(r + "/count.json"): old = open(r + "/count.json").read(); subprocess.run([PY, "-B", f"{W}/scripts/cim_count.py", r], check=True, stdout=subprocess.DEVNULL); n += 1; q[r[len(W) + 1:]] = open(r + "/count.json").read() == old
    bad = [k for k, v in q.items() if not v]; json.dump({"programs_counted_again": len(q), "equal": len(q) - len(bad), "different": bad, "equal_programs": {k: sha(f"{W}/{k}/count.json") for k, v in q.items() if v and k.startswith("runs/pim")}}, open(W + "/runs/recount.json", "w"), indent=1); print("counted again from the programs:", len(q), "equal:", len(q) - len(bad), bad); assert not bad


def export(m, s):
    ""
    c = [t for t in (f"{m}_s{s}_o5", f"{m}_s{s}", f"{m}_s{s}_o14", f"{m}_s{s}_o4", f"{m}_s{s}_o11", f"{m}_s{s}_o10") if os.path.exists(f"{W}/onnx/{t}.json") and J(f"{W}/onnx/{t}.json")["status"] == "exported"]
    return next((t for t in c if t in paths), c[0] if c else None)


def pim_front(t):
    r = f"{W}/runs/pim_front/{t}"; log = rd(r + "/log"); rc = int(rd(r + "/rc") or -1); m = re.search(r"operation:\s+(\S+)\s+not considered", log); last = [l for l in log.split("\n") if l.strip()][-1:] or [""]
    if m: return {"accepted": False, "class": "unlisted operator", "detail": m.group(1)}
    if rc != 0: return {"accepted": False, "class": "model file above 2 GB" if "EncodeError" in log else "front-end crash", "detail": last[0][:120]}
    ops = {n["out"]: n["op"] for n in J(f"{W}/onnx/{t}.json")["nodes"]}; g = J(glob.glob(r + "/*.json")[0])["node_list"]; dele = re.findall(r"^delete node (\S+)", log, flags=re.M)
    silent = collections.Counter(o for o in ops.values() if o in ("Mul", "Clip", "BatchNormalization", "Sigmoid", "Sub", "Div", "LRN"))
    return {"accepted": True, "class": "accepted", "unlisted_operators_accepted_without_a_message": dict(silent), "graph_nodes": len(g), "path_visits": paths[t]["visits"], "path_bytes": paths[t]["bytes"]}


def pim_nodes(run, t):
    ""
    d = J(run + "/count.json"); ops = {n["out"]: n["op"] for n in J(f"{W}/onnx/{t}.json")["nodes"]} if t else {}; q = collections.OrderedDict()
    def add(k, ok, listed): e = q.setdefault(k, {"nodes": 0, "with_instructions": 0, "listed": listed}); e["nodes"] += 1; e["with_instructions"] += bool(ok)
    sig = "VSIGMOID without layer" in d["without_node"] or any("VSIGMOID" in n["instructions"] for n in d["nodes"])
    for n in d["nodes"]:
        o = n["operation"]; out = 1
        for v in n["output_dim"]: out *= v
        work = sum(v for k, v in n["instructions"].items() if k not in ("VER",))
        if o == "OP_ELTWISE" and ops.get(n["name"]) == "Mul": add("product (Mul)", work, False)
        elif o in LISTED: add(LISTED[o], work, True)
        elif o in UNLISTED: add(UNLISTED[o], work, False)
        if n["with_act"]: a = ACT.get(n["act_type"], "VRELU"); ok = n["elements"].get(a, 0) >= out or (a == "VSIGMOID" and sig); add("fused " + {"VRELU": "ReLU", "VTANH": "Tanh", "VSIGMOID": "Sigmoid"}[a], ok, a == "VRELU")
    miss_l = {k: v["nodes"] - v["with_instructions"] for k, v in q.items() if v["listed"] and v["nodes"] > v["with_instructions"]}; miss_u = {k: v["nodes"] - v["with_instructions"] for k, v in q.items() if not v["listed"] and v["nodes"] > v["with_instructions"]}
    return {"kinds": q, "listed_without_instructions": miss_l, "unlisted_without_instructions": miss_u, "instructions": d["instructions"], "canonical_sha256": d["canonical_sha256"]}


def pim(t, mode, bld):
    f = pim_front(t); r = {"export": t, "front_end": f, "stage1": f["accepted"], "stage2": False, "stage3": False}
    if not f["accepted"]: r["class"] = f["class"]; r["detail"] = f["detail"]; return r
    tries = []; run = None
    for l in LADDER:
        p = f"{W}/runs/pim/{t}__{mode}__{bld}__{l}"; c = classify(p)
        if c is None and t.startswith("regnet_y_16gf") and bld != "repair":
            q = classify(f"{W}/runs/pim/{t}__{mode}__repair__{l}")
            if q and q["class"] == "capacity": tries.append({"cores": l, "class": "capacity", "from": "the repaired build (amendment 11)"}); continue
        if c is None: break
        tries.append({"cores": l, **{k: c[k] for k in ("class", "rc", "tries", "peak_gib", "last_message")}})
        if c["class"] == "compiled": run = p; break
    r["sizes"] = tries
    if t.startswith("efficientnet") and mode == "element" and not tries: r.update({"class": "endless loop", "inherited": "from batch mode (amendment 5)"}); return r
    if not tries: r["class"] = "NOT RUN"; return r
    if not run: r["class"] = next((q["class"] for q in tries if q["class"] == "abort at an element-wise product"), tries[-1]["class"]); r["largest_size_tried"] = tries[-1]["cores"]; r["complete"] = r["class"] in ("path walk", "endless loop", "its own check fails") or tries[-1]["cores"] == LADDER[-1]; return r
    r["stage2"] = True; r["cores"] = tries[-1]["cores"]; r["run"] = run[len(W) + 1:]; c = pim_nodes(run, t); r["count"] = c; rp = J(run + "/replay.json")
    if rp: r["replay"] = {k: rp[k] for k in ("within_1e5", "inputs", "max_output_rel_error", "max_inner_rel_error", "compared_nodes", "same_decision", "k3_batch_vs_single")}
    if c["listed_without_instructions"] or c["unlisted_without_instructions"]: r["class"] = "compiled, operators without instructions"
    elif mode == "batch": r["class"] = "compiled, not executable end to end"
    elif rp is None: r["class"] = "compiled, REPLAY MISSING"
    elif rp["within_1e5"] == 200: r["class"] = "computes the network"; r["stage3"] = True
    else: r["class"] = "compiled, outputs differ"
    v = run + "/shipped_verifier"
    if os.path.exists(v + "/rc"): p = [float(x) for x in re.findall(r"^([0-9.e+-]+) %$", rd(v + "/log"), flags=re.M)]; r["shipped_verifier"] = {"rc": int(rd(v + "/rc")), "layers_printed": len(p), "largest_mean_error_percent": max(p) if p else None, "last_layer_mean_error_percent": p[-1] if p else None}
    return r


def cim(m):
    e = J(f"{W}/onnx/{m}_s32.json"); r = {"stage1": False, "stage2": False, "stage3": False}
    if e["status"] == "undefined": r.update({"class": "not defined at its fixed 32 x 32 input", "detail": e["error"][:140]}); return r
    p = f"{W}/runs/cim/{m}_s32__c64"; log = rd(p + "/log")
    if not os.path.exists(p + "/rc"): r["class"] = "NOT RUN"; return r
    rc = int(rd(p + "/rc")); r["rc"] = rc; r["stage1"] = "CG compilation completed" in log; err = [l.strip() for l in log.split("\n") if re.match(r"\w*Error\b", l.strip())][-1:] or [""]; site = re.findall(r'File ".*?cim_compiler/(\S+?)", line (\d+)', log)[-1:]
    if rc == 0 and os.path.exists(p + "/count.json"):
        c = J(p + "/count.json"); r["stage2"] = c["simulation_report"]; r["count"] = {k: v for k, v in c.items() if k != "nodes"}
        miss = {k: v for k, v in c["nodes_without_instruction"].items() if k not in ("Flatten", "Reshape", "Concat", "Constant", "Dropout", "Identity")}
        r["class"] = "compiled, operators without instructions" if miss else "compiled, no path to execute it"; r["without_instructions"] = miss; r["layout_nodes_without_instructions"] = {k: v for k, v in c["nodes_without_instruction"].items() if k in ("Flatten", "Concat", "Reshape")}
        r["additions_with_the_tensor_s_length"] = sum(v[0] for v in c["add_shapes_count_sum_product"].values() if v[1] == v[2]); return r
    r["detail"] = err[0][:160]; r["site"] = ":".join(site[0]) if site else None
    if "Depthwise separable convolution is not considered" in log: r["class"] = "grouped convolution"
    elif (site and site[0][0] == "cg/preprocess/graph.py") or any(k in log for k in ("FC cut invalid", "expected exactly one", "no FC nodes found", "Every node should have only one output", "Some blocks have no key")): r["class"] = "graph structure"
    elif "Cannot partition network" in log: r["class"] = "capacity"
    elif e.get("external") and site and site[0][0] == "cg/preprocess/model_preprocess.py": r["class"] = "model file above 2 GB"
    else: r["class"] = "crash"
    return r


def main():
    if "--recount" in sys.argv: recount()
    res = {"package": "C1", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "protocol_lock": open(W + "/PROTOCOL.lock").read().split("\n"), "sets": {"A": A, "B": B, "C": C}, "networks": {}}
    for m in C:
        row = {"sets": [s for s, L in (("A", A), ("B", B), ("C", C)) if m in L]}
        for tag, s in [("32", 32)] * (m in A) + [("full", side(m))]:
            t = export(m, s)
            row[tag] = {"export": t, "export_record": {k: v for k, v in J(f"{W}/onnx/{t}.json").items() if k in ("opset", "repairs", "sha256", "ops", "rel_error_vs_torch", "side")}} if t else {"export": None}
            if t: row[tag].update({"pimcomp_batch": pim(t, "batch", "release"), "pimcomp_element": pim(t, "element", "readme")})
            if t and t.endswith("_o5"): row[tag]["as_exported"] = {"pimcomp_batch": pim(t[:-3], "batch", "release")["class"], "pimcomp_element": pim(t[:-3], "element", "readme")["class"], "last_message": classify(f"{W}/runs/pim/{t[:-3]}__element__readme__12x12")["last_message"]}
            if t and t in paths and paths[t]["visits"] > 1e9 and not t.startswith("efficientnet"): row[tag].update({"pimcomp_batch_repaired": pim(t, "batch", "repair"), "pimcomp_element_repaired": pim(t, "element", "repair")})
        row["cimflow_32"] = cim(m); res["networks"][m] = row

    def table(L, tag, col, fallback=None):
        c = collections.OrderedDict(accepted=0, compiled=0, computes=0); cl = collections.Counter(); who = collections.defaultdict(list)
        for m in L:
            r = res["networks"][m][tag] if col == "cimflow" else res["networks"][m][tag].get(col); r = r or (res["networks"][m][tag].get(fallback) if fallback else None) or {"stage1": False, "stage2": False, "stage3": False, "class": "limit of our scripts"}
            c["accepted"] += r["stage1"]; c["compiled"] += r["stage2"]; c["computes"] += r["stage3"]; cl[r["class"]] += 1; who[r["class"]].append(m)
        return {**c, "of": len(L), "classes": dict(cl.most_common()), "members": dict(who)}
    T = res["counts"] = {}
    for s, L, tag in (("A", A, "32"), ("B", B, "full"), ("C", C, "full")):
        T[s] = {"pimcomp_batch": table(L, tag, "pimcomp_batch"), "pimcomp_element": table(L, tag, "pimcomp_element"), "pimcomp_batch_with_repaired_path_walk": table(L, tag, "pimcomp_batch_repaired", "pimcomp_batch"),
                "pimcomp_element_with_repaired_path_walk": table(L, tag, "pimcomp_element_repaired", "pimcomp_element"), "mimarsinan": None}
        if s in "AC": T[s]["cimflow"] = table(L, "cimflow_32", "cimflow")

    def nodes(L, tag, cols):
        q = collections.OrderedDict(); n = 0
        for m in L:
            r = next((res["networks"][m][tag].get(c) for c in cols if (res["networks"][m][tag].get(c) or {}).get("stage2")), None)
            if not r: continue
            n += 1
            for k, v in r["count"]["kinds"].items(): e = q.setdefault(k, [0, 0]); e[0] += v["with_instructions"]; e[1] += v["nodes"]
        return {"programs": n, "with_instructions_of_nodes": {k: f"{a} of {b}" for k, (a, b) in q.items()}}
    res["nodes"] = {f"{s} {c}": nodes(L, tag, cc) for s, L, tag in (("A", A, "32"), ("B", B, "full"), ("C", C, "full")) for c, cc in (("batch", ["pimcomp_batch"]), ("element", ["pimcomp_element"]), ("batch, repaired walk only", ["pimcomp_batch_repaired"]), ("element, repaired walk only", ["pimcomp_element_repaired"]))}
    comp = [m for m in C if res["networks"][m]["cimflow_32"]["stage2"]]; cw = collections.Counter(); lo = [1, 0]; ea = [0, 0]
    for m in comp:
        c = res["networks"][m]["cimflow_32"]["count"]; cw.update(c["nodes_without_instruction"])
        for k, (n, a, b) in c["add_shapes_count_sum_product"].items(): ea[0] += n; ea[1] += n * (a < b)
    res["cimflow_nodes_without_instructions"] = {"programs": len(comp), "nodes": dict(cw), "addition_instructions": ea[0], "of_these_shorter_than_their_tensor": ea[1], "programs_with_one_global_read_address": sum(len(res["networks"][m]["cimflow_32"]["count"]["global_read_addresses"]) == 1 for m in comp), "programs_with_a_weight_file": sum(bool(res["networks"][m]["cimflow_32"]["count"]["weight_files"]) for m in comp)}

    mac = J(W + "/runs/macs.json") or {}
    res["cimflow_share_of_multiply_accumulates"] = {m: mac.get(f"{m}_s32") for m in comp}

    sv = {m: res["networks"][m]["full"]["pimcomp_batch"]["shipped_verifier"] for m in B if "shipped_verifier" in res["networks"][m]["full"]["pimcomp_batch"]}; sq = {}
    for md in ("batch", "element"):
        t = rd(f"{W}/runs/pim_shipped/squeezenet__{md}__release__12x12/shipped_verifier/log"); q = re.findall(r"^(\S+)\n\d+ \* \d+\n([0-9.e+-]+) %$", t, flags=re.M); q = sorted(((float(b), a) for a, b in q), reverse=True); sq[md] = {"layers": len(q), "largest": q[0] if q else None, "second": q[1] if len(q) > 1 else None}
    first = {}
    for m, v in sv.items():
        t = rd(W + "/" + res["networks"][m]["full"]["pimcomp_batch"]["run"] + "/shipped_verifier/log"); q = [(float(b), a) for a, b in re.findall(r"^(\S+)\n[\d *]+\n([0-9.e+-]+) %$", t, flags=re.M)]; z = sorted(q, reverse=True); first[m] = {"largest": z[0], "is_first_layer": z[0][1] == J(W + "/" + res["networks"][m]["full"]["pimcomp_batch"]["run"] + "/count.json")["nodes"][1]["name"], "second": z[1][0]}
    res["shipped_verifier_batch_mode"] = {"set_B_programs": len(sv), "all_exit_0": all(v["rc"] == 0 for v in sv.values()), "largest_error_at_first_convolution": sum(v["is_first_layer"] for v in first.values()), "range_of_that_error_percent": [min(v["largest"][0] for v in first.values()), max(v["largest"][0] for v in first.values())] if first else None, "largest_error_of_any_other_layer_percent": max(v["second"] for v in first.values()) if first else None, "per_network": first, "shipped_squeezenet": sq}

    ctl = res["controls"] = {"K1_pimcomp_shipped_graphs": {}, "K1_cimflow_shipped_models": {}, "K2": {}, "K4_repair_same_program": {}, "K5_readme_entry_same_program": {}}
    for p in sorted(glob.glob(W + "/runs/pim_shipped/*")):
        c = classify(p)
        if c: ctl["K1_pimcomp_shipped_graphs"][p.split("/")[-1]] = {"class": c["class"], "message": c["last_message"], **({"with_instructions_of_nodes": {k: f"{v['with_instructions']} of {v['nodes']}" for k, v in pim_nodes(p, None)["kinds"].items()}} if c["class"] == "compiled" else {})}
    for p in sorted(glob.glob(W + "/runs/cim/shipped_*")):
        c = J(p + "/count.json"); ctl["K1_cimflow_shipped_models"][p.split("/")[-1]] = {"rc": int(rd(p + "/rc") or -1), **({k: c[k] for k in ("cg_kinds", "nodes_without_instruction", "add_shapes_count_sum_product", "isa_add_lengths", "isa_adds_match_sum", "global_read_addresses", "weight_files")} if c else {})}
    for p in sorted(glob.glob(W + "/runs/k2/*")): r, q = J(p + "/replay.json"), J(p + "/removed.json"); ctl["K2"][p.split("/")[-1]] = {**q, "within_1e5": r["within_1e5"], "max_output_rel_error": r["max_output_rel_error"], "max_inner_rel_error": r["max_inner_rel_error"]}
    for key, a, b in (("K4_repair_same_program", None, "repair"), ("K5_readme_entry_same_program", "release", "readme")):
        for p in sorted(glob.glob(f"{W}/runs/pim/*__{b}__*")):
            t, mode, _, l = p.split("/")[-1].split("__"); o = a or ("release" if mode == "batch" else "readme"); q = f"{W}/runs/pim/{t}__{mode}__{o}__{l}"; x, y = J(p + "/count.json"), J(q + "/count.json")
            if x and y and q != p: ctl[key][f"{t} {mode} {l}"] = x["canonical_sha256"] == y["canonical_sha256"]
    ctl["recount_from_the_kept_programs"] = {k: v for k, v in (J(W + "/runs/recount.json") or {}).items() if k != "equal_programs"}; ctl["K6_second_count"] = J(W + "/runs/k6.json"); ctl["K3_largest_batch_vs_single"] = max([J(p)["k3_batch_vs_single"] for p in glob.glob(W + "/runs/pim/*/replay.json")] or [None])
    json.dump(res, open(W + "/results.json", "w"), indent=1)
    for s in T:
        for c, v in T[s].items():
            if v: print(f"set {s} {c:42s} accepted {v['accepted']:2d} compiled {v['compiled']:2d} computes {v['computes']:2d} of {v['of']}  {v['classes']}")
    for k, v in res["nodes"].items(): print(k, v["programs"], v["with_instructions_of_nodes"])
    print("CIMFlow", res["cimflow_nodes_without_instructions"]); print("verifier", {k: v for k, v in res["shipped_verifier_batch_mode"].items() if k != "per_network"}); print("K2", {k: (v["operation"], v["within_1e5"]) for k, v in ctl["K2"].items()}); print("K3", ctl["K3_largest_batch_vs_single"]); print("K4", collections.Counter(ctl["K4_repair_same_program"].values()), "K5", collections.Counter(ctl["K5_readme_entry_same_program"].values()))


if __name__ == "__main__": main()
