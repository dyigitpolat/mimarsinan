""
import json, sys
from pathlib import Path
R = Path("records/revision"); NETS = {"R18-w100", "R18-w071", "R18-w050", "R10-s128_224_256_256"}; out = {}
F = [R / "equal_area/out" / f for f in ("jobs_multi.json", "jobs_multi40.json", "jobs_single.json")] + [R / "priced_results/out_rc3/jobs_fronts.json"] + sorted((R / "cost_analyses/out").glob("jobs2*.json")) + sorted((R / "dram_interface/out").glob("jobs_*.json"))
for f in F:
    for j in json.loads(f.read_text()):
        if j.get("arch") not in NETS or not (j.get("N") == 242 or (j.get("N") == 740 and str(j["id"]).startswith("s_"))): continue
        k = dict(j["keys"]); k["carry_buffer_bytes"] = 40960; b = int(k.get("batch_pipeline_slots") or 1)
        if b > 16: continue
        key = json.dumps([j["arch"], j["N"], k], sort_keys=True); s = f"{f.parent.parent.name}/{f.name}:{j['id']}"
        if key in out: out[key]["src"].append(s); continue
        out[key] = dict(id=str(j["id"]) if str(j["id"])[0] in "ksr" else f"{f.stem}_{j['id']}", arch=j["arch"], N=j["N"], B=b, keys=k, src=[s])
ids = {}
for j in out.values():
    if j["id"] in ids: j["id"] = j["src"][0].split("/")[0] + "_" + j["id"]
    assert j["id"] not in ids, j["id"]; ids[j["id"]] = 1
json.dump(list(out.values()), open(sys.argv[1], "w"), indent=0)
import collections; print(len(out), collections.Counter((j["arch"], j["N"], j["B"]) for j in out.values()))
