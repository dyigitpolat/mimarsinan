""
import sys, json, collections, gc, hashlib
gc.disable(); run = sys.argv[1]; d = json.load(open(run + "/output/VerificationInfo.json")); nl = d["node_list"]
D2 = ("destination_address", "destination_offset", "element_num"); V2 = ("source_1_address", "source_1_offset", "source_2_address", "source_2_offset") + D2 + ("node_index",)
READ = {"SEND": ("comm_index", "source_address", "element_num"), "RECV": ("comm_index", "destination_address", "element_num"),
        "LD": ("node_index", "stage", "source_address", "source_offset") + D2, "ST": ("node_index", "source_address", "source_offset", "destination_offset", "element_num"),
        "MVMUL": ("source", "source_address", "source_offset", "input_element_num", "destination_address", "destination_offset", "output_element_num"),
        "LLDI": D2 + ("imm_value",), "VVADD": V2, "VVMUL": V2, "VVMAX": V2, "LMV": ("source_address", "source_offset") + D2, "VRELU": ("source_address", "source_offset") + D2,
        "VER": ("source_address", "source_offset", "element_num", "node_index", "input_cycle_index")}
n_ins = [collections.Counter() for _ in nl]; n_el = [collections.Counter() for _ in nl]; other = collections.Counter(); ag = d["AG_info"]; idx = {n["name"]: i for i, n in enumerate(nl)}
h = hashlib.sha256(json.dumps([nl, ag, d["reshape_info"], d["comm_pair_total_num"]], sort_keys=True).encode()); noindex = 0
for core in d["instruction"]["core_list"]:
    last = {}; buf = []
    for i in core or []:
        op = i["operation"]; f = READ.get(op); buf.append((op,) + (tuple(i.get(k) for k in f) if f else tuple(sorted((k, str(v)) for k, v in i.items() if k not in ("input_cycle_index", "imm_value")))))
        if op == "MVMUL": k = idx[ag[i["source"]]["node_name"]]
        elif op in ("SEND", "RECV"): other[op] += 1; continue
        elif op in ("VRELU", "VTANH", "VSIGMOID") and i.get("stage") == "MAIN": k = last.get(i["destination_address"], -1); noindex += k != i["node_index"]
        else: k = i["node_index"]
        if "destination_address" in i and op not in ("ST", "VER"): last[i["destination_address"]] = k
        if k < 0: other[op + " without layer"] += 1; continue
        n_ins[k][op] += 1; n_el[k][op] += i["output_element_num"] if op == "MVMUL" else i.get("element_num", 0)
    h.update(repr(buf).encode())
out = [{"index": k, "name": n["name"], "operation": n["operation"], "with_act": n.get("with_act", 0), "act_type": n.get("act_type"), "output_dim": n["output_dim"], "provider_num": n.get("provider_num"), "eletype": (n.get("param") or {}).get("eletype"),
        "instructions": dict(n_ins[k]), "elements": dict(n_el[k])} for k, n in enumerate(nl)]
json.dump({"nodes": out, "without_node": dict(other), "cores": len(d["instruction"]["core_list"]), "instructions": sum(sum(c.values()) for c in n_ins) + sum(other.values()), "activation_index_differs": noindex,
           "comm_pairs": d["comm_pair_total_num"], "canonical_sha256": h.hexdigest()}, open(run + "/count.json", "w"), indent=1)
print("nodes", len(out), "instructions", sum(sum(c.values()) for c in n_ins), h.hexdigest())
