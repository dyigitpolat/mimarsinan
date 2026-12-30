""
import sys, json, subprocess, os, collections
import numpy as np
C = json.load(open(os.path.join(os.path.dirname(sys.argv[2]) or ".", "operator_counts.json")))["programs"]["PIMCOMP-NN, default mode"]; out = {}
for prog, net in json.load(open(sys.argv[1]))["PIMCOMP-NN, default mode"]:
    d = json.loads(subprocess.run(["zstd", "-dc", prog], capture_output=True, check=True).stdout if prog.endswith(".zst") else open(prog, "rb").read()); nl = d["node_list"]; name = net.split("/")[-1][:-5]
    size = [int(np.prod(n["output_dim"][:n["output_dim_num"]])) for n in nl]; stored, loaded = ([np.zeros(s, bool) for s in size] for _ in range(2)); readers = collections.defaultdict(set)
    for core in d["instruction"]["core_list"]:
        for i in core or []:
            if i["operation"] == "ST": k, a = -i["destination_address"], i["destination_offset"]; assert a + i["element_num"] <= size[k]; stored[k][a:a + i["element_num"]] = True
            elif i["operation"] == "LD" and i["stage"] != "BIAS": k, a = -i["source_address"], i["source_offset"]; assert a + i["element_num"] <= size[k]; loaded[k][a:a + i["element_num"]] = True; readers[i["node_index"]].add(k)
    trivial = [p for p in C[name]["poolings"] if p["nothing_to_compute"]]
    passes = {k for k, n in enumerate(nl) if n["operation"] == "OP_FLATTEN" or (n["operation"] == "OP_POOL" and n["output_dim"][1:4] == nl[n["provider_index"][0]]["output_dim"][1:4] and any(p["output"] == n["output_dim"][1:4] for p in trivial))}
    assert sum(nl[k]["operation"] == "OP_POOL" for k in passes) == len(trivial); reached = {0}; new = True
    while new: add = {k for k in range(1, len(nl)) if k not in reached and ((stored[k].any() and readers[k] & reached) or (k in passes and set(nl[k]["provider_index"]) & reached))}; new = bool(add); reached |= add
    end = [k for k, n in enumerate(nl) if k and not n.get("consumer_index")]; weighted = [k for k, n in enumerate(nl) if n["operation"] in ("OP_CONV", "OP_FC")]
    missing = [k for k in range(1, len(nl)) if loaded[k].any() and not (loaded[k] & stored[k]).any()]
    out[name] = {"layers": len(nl) - 1, "layers_with_weights": len(weighted), "of_these_stored_completely": sum(bool(stored[k].all()) for k in weighted), "layers_loaded_but_never_stored": len(missing), "of_these_with_something_to_compute": len([k for k in missing if k not in passes]), "values_loaded_but_never_stored": int(sum((loaded[k] & ~stored[k]).sum() for k in range(1, len(nl)))), "layers_with_weights_reached_by_the_image": len(set(weighted) & reached), "network_output_reached_by_the_image": bool(set(end) & reached), "network_output_stored": bool(stored[end[0]].any())}; print(name, out[name], flush=True)
R = out.values(); json.dump({"summary": {"programs": len(out), "load_a_result_that_no_instruction_stores": sum(r["of_these_with_something_to_compute"] > 0 for r in R), "network_output_reached_by_the_image": sum(r["network_output_reached_by_the_image"] for r in R), "layers_with_weights": sum(r["layers_with_weights"] for r in R), "of_these_stored_completely": sum(r["of_these_stored_completely"] for r in R), "of_these_reached_by_the_image": sum(r["layers_with_weights_reached_by_the_image"] for r in R)}, "programs": out}, open(sys.argv[2], "w"), indent=1); print(json.load(open(sys.argv[2]))["summary"])
