""
import json, glob
K = json.load(open('../priced_results/out_rc3/jobs_fronts.json')); seen = {json.dumps([j['arch'], j['N'], dict(j['keys'], carry_buffer_bytes=0)], sort_keys=True) for j in K}; M = []; n = 0
def keys_of(r):
    k = {"layer_replication": True, "carry_buffer_bytes": 40960}
    if r["mode"] != "fill": k["layer_copies"] = {"allocation": "group", "copies": {str(a): int(b) for a, b in sorted(r["copies"].items(), key=lambda x: int(x[0]))}}
    if r["mode"] == "free": l = [len(x) for x in r["part"]]; k["wavefront_group_ends"] = [sum(l[:i + 1]) - 1 for i in range(len(l) - 1)]
    elif r.get("G"): k["wavefront_group_cores"] = r["G"]
    if r["B"] > 1: k["batch_pipeline_slots"] = r["B"]
    if r["P"] * r["B"] > 8192: k["max_schedule_passes"] = 32768
    return k
for f in sorted(glob.glob('out/rec40_*.json')):
    for i, r in enumerate(json.load(open(f))):
        n += 1; k = keys_of(r); q = json.dumps([r['arch'], r['N'], dict(k, carry_buffer_bytes=0)], sort_keys=True)
        if q in seen: continue
        seen.add(q); M.append(dict(id=f"r{len(M)}", arch=r['arch'], N=r['N'], B=r['B'], side='rewrite', keys=k, src=[f"{f}:{i}"], expect=dict(P=r['P'], written=r['written'], need=r['buf_need'], W=r['W'], cross=r['cross']), variants=[["study", "one"], ["study", "eight"], ["g22", "host"]] if r['B'] == 1 else [["study", "one"], ["study", "eight"]]))
json.dump(M, open('out/jobs_multi40.json', 'w'), indent=0); print(n, 'plans', len(M), 'new')
