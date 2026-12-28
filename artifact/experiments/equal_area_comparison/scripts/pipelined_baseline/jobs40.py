""
import json, sys, glob
from pathlib import Path
D = Path(sys.argv[1]); K = json.loads(Path("records/revision/priced_results/out_rc3/jobs_fronts.json").read_text()); S, seen = [], {}
def add(j):
    q = json.dumps([j["arch"], j["N"], j["keys"]], sort_keys=True)
    if q in seen: seen[q]["also"].append(j["id"]); return
    j["also"] = []; seen[q] = j; S.append(j)
for f in sorted(glob.glob(str(D / "plans40_*.json"))):
    for j in json.loads(Path(f).read_text()): add(j)
M = []
for j in K:
    k = dict(j["keys"], carry_buffer_bytes=40960); assert j["keys"]["carry_buffer_bytes"] == 32768
    if j["side"] == "once": add(dict(id=f"k{j['id']}", arch=j["arch"], N=j["N"], B=j["B"], side="once", keys=k, src=j["src"], expect=j["expect"], variants=[["study", "none"], ["g22", "host"]]))
    else: M.append(dict(id=f"k{j['id']}", k_id=j["id"], arch=j["arch"], N=j["N"], B=j["B"], side="rewrite", keys=k, src=j["src"], expect=j["expect"], variants=[["study", "one"], ["study", "eight"], ["g22", "host"]] if j["B"] == 1 else [["study", "one"], ["study", "eight"]]))
(D / "jobs_single.json").write_text(json.dumps(S, indent=0)); (D / "jobs_multi.json").write_text(json.dumps(M, indent=0)); print(len(S), "single", len(M), "multi")
