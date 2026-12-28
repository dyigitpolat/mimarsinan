""
import sys, json, glob, os, collections, math, re
W = "records/revision/published_compilers"; run = sys.argv[1].rstrip("/"); name = os.path.basename(run).split("__")[0]
if name.startswith("shipped"):
    import onnx
    g = onnx.load(glob.glob(run + "/out/*.onnx")[0]).graph; nodes = [{"name": n.name, "op": n.op_type, "out": n.output[0], "in": list(n.input), "group": next((a.i for a in n.attribute if a.name == "group"), 1)} for n in g.node if n.op_type != "Constant"]
    dims = {t.name: list(t.dims) for t in g.initializer}; [n.update(w=dims.get(n["in"][1]) if len(n["in"]) > 1 else None) for n in nodes]
else: nodes = json.load(open(f"{W}/onnx/{name}.json"))["nodes"]
cg_f = [f for f in glob.glob(run + "/out/pipeline/*/instructions_*.json")]; isa_f = glob.glob(run + "/out/pipeline/*/isa_*.json"); sim_f = glob.glob(run + "/out/pipeline/*/simulation_*.txt")
cg, isa = json.load(open(cg_f[0])), json.load(open(isa_f[0])); batch = int(re.search(r"_batch(\d+)", cg_f[0]).group(1))
kinds = collections.Counter(); conv, add, addshape, stages = collections.Counter(), collections.Counter(), collections.Counter(), set(); nconv = collections.Counter(); nadd = collections.Counter(); dw = collections.Counter(); reads = writes = 0
for k, v in cg.items():
    if not k.startswith("core_"): continue
    for s, st in v["stages"].items():
        stages.add(s)
        for i in st["instructions"]:
            o = i["op"]; kinds[o] += 1; c = st["cluster_id"]; reads += o == "read"; writes += o == "write"
            if o == "conv": conv[c] += i["attr"]["W_shape"][0]; nconv[c] += 1
            if o == "depthwise_conv": dw[int(i["attr"]["group"])] += 1
            if o == "add": add[c] += i["attr"]["shape"][1]; nadd[c] += 1; addshape[tuple(i["attr"]["shape"])] += 1
GB = 524288 + 262144 + 262144 + 1024 + 8192 + 512 + 2048; IN, OUT = 524288, 786432
lens, src, dst, ops = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
for k, l in isa.items():
    if k == "metadata": continue
    r = {}
    for i in l:
        o = i["opcode"]; ops[f"{o:06b}" + (f"/{i['funct']}" if "funct" in i else "")] += 1
        if o == 0b101100: r[i["rd"]] = i["imm"]
        elif o == 0b110000:
            a, b = r.get(i["rs"], 0) + i.get("imm", 0), r.get(i["rd"], 0)
            if a >= GB: src[a] += 1
            if b >= GB: dst[b] += 1
        elif o == 0b010100 and i.get("funct") == 0 and (i["rs"], i["rt"], i["rd"], i["re"]) == (1, 2, 4, 3) and r.get(1) == IN and r.get(2) == IN + r.get(3, -1) and r.get(4) == OUT: lens[r[3]] += 1
prod = {n["out"]: n for n in nodes}; rows = []; fused = 0

for n in nodes:
    o = n["op"]; q = {"name": n["name"], "op": o}
    if o == "Conv" and n.get("group", 1) > 1 and n["w"][1] == 1: q["instructions"] = dw[n["group"]]; q["channels_images"] = [1, 1]
    elif o == "Conv":
        parts = [c for c in conv if c == n["name"] or c.startswith(n["name"] + "_Conv_part")]; q["instructions"] = sum(nconv[c] for c in parts); q["channels_images"] = [sum(conv[c] for c in parts), (n.get("w") or [0])[0] * batch * max(1, len(parts))]
    elif o == "Add": q["instructions"] = "in its cluster"
    elif o == "Relu" and n["in"][0] in prod and prod[n["in"][0]]["op"] == "Conv": q["instructions"] = "clamp of the convolution kernel"; fused += 1
    else: q["instructions"] = 0
    rows.append(q)
want = {str(s): [c, sum(s), math.prod(s)] for s, c in addshape.items()}
splits = sum(max(0, len([c for c in conv if c.startswith(n["name"] + "_Conv_part")]) - 1) for n in nodes if n["op"] == "Conv")
rec = {"name": name, "batch": batch, "stages": len(stages), "cg_kinds": dict(kinds), "conv_nodes": sum(n["op"] == "Conv" for n in nodes), "conv_nodes_with_instructions": sum(r["op"] == "Conv" and r["instructions"] > 0 for r in rows),
       "conv_channels_complete": all(r["channels_images"][0] >= r["channels_images"][1] for r in rows if r["op"] == "Conv"), "add_nodes": sum(n["op"] == "Add" for n in nodes), "adds_of_split_convolutions": splits, "add_instructions": sum(addshape.values()),
       "add_shapes_count_sum_product": want, "isa_add_lengths": {str(k): v for k, v in sorted(lens.items())}, "isa_adds_match_sum": dict(lens) == dict(sum((collections.Counter({sum(s): c}) for s, c in addshape.items()), collections.Counter())),
       "relu_in_kernel": fused, "nodes_without_instruction": dict(collections.Counter(r["op"] for r in rows if r["instructions"] == 0)), "global_read_addresses": {str(k): v for k, v in src.items()}, "global_write_addresses": {str(k): v for k, v in dst.items()}, "cg_reads": reads, "cg_writes": writes,
       "weight_files": [os.path.basename(f) for f in glob.glob(run + "/out/pipeline/*/*") if not re.search(r"(instructions_|isa_|simulation_|run_info)", os.path.basename(f))], "simulation_report": bool(sim_f), "nodes": rows}
json.dump(rec, open(run + "/count.json", "w"), indent=1); print({k: v for k, v in rec.items() if k not in ("nodes",)})
