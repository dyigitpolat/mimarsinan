""
import sys, json, os
run, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; d = json.load(open(run + "/output/VerificationInfo.json")); n = 0
for c in d["instruction"]["core_list"]:
    if c:
        q = [i for i in c if not (i.get("node_index") == k and i["operation"] not in ("SEND", "RECV"))]; n += len(c) - len(q); c[:] = q
os.makedirs(out + "/output", exist_ok=True); json.dump(d, open(out + "/output/VerificationInfo.json", "w")); json.dump({"removed_node": d["node_list"][k]["name"], "operation": d["node_list"][k]["operation"], "removed_instructions": n, "source": run}, open(out + "/removed.json", "w")); print(out, d["node_list"][k]["operation"], n)
