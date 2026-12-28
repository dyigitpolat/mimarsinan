""
import importlib.util, json, sys, time
from pathlib import Path
from nets import *
ROOT, out = Path(sys.argv[1]), Path(sys.argv[2]); sp = importlib.util.spec_from_file_location("pairs_stats", "records/06_build/headline_v46_pairs/pairs_stats.py"); PS = importlib.util.module_from_spec(sp); sp.loader.exec_module(PS)
rows, missing, exceptions = [], [], []
for k in KEYS:
    f = ROOT / "rows" / k / "b3.json"
    if not f.is_file(): missing.append(k); continue
    r = json.loads(f.read_text()); rows.append(r)
    for c, v in r["conditions"].items():
        if v is False: exceptions.append({"row": k, "condition": c})
ev = [json.loads(l) for l in open(ROOT / "events.jsonl")] if (ROOT / "events.jsonl").is_file() else []
def of(t, w): return [next((r.get(w) for r in rows if r["tag"] == t and r["seed"] == s), None) for s in SEEDS]
gains = {}
for up, low in (("x1", "fill"), ("x07", "fill"), ("fill", "half"), ("x1", "half"), ("x07", "half")):
    for name, w in (("deployed", "deployment_correct"), ("training code, CPU float32", "training_code_correct"), ("training code, record of the run", "training_record_correct")):
        a, b = of(up, w), of(low, w)
        if None in a + b: continue
        q = PS.paired([i - j for i, j in zip(a, b)]); gains.setdefault(f"{NETS[up][0]} over {NETS[low][0]}", {})[name] = dict(counts=[a, b], differences_images=q["d_images"], mean_pp=round(q["mean_pp"], 4), sd_pp=round(q["sd_pp"], 4), lower_95_one_sided_pp=round(q["lower_pp"], 4), p_one_sided=q["p"])
o = dict(package="B3", record=bool(rows) and all(r["record"] for r in rows) and not missing, made=time.strftime("%Y-%m-%d %H:%M:%S %z"), protocol_sha256=sha(B3 / "PROTOCOL.md") if (B3 / "PROTOCOL.md").is_file() else None, split="development, 5,000 images", deployments=rows, missing=missing, exceptions=exceptions, development_gains=gains,
         jobs_ended_by_their_memory_cap=[{k: e[k] for k in ("t", "job", "gb")} for e in ev if e["event"] == "memory cap"], failed_jobs=[{k: e[k] for k in ("t", "job", "rc")} for e in ev if e["event"] == "end" and e["rc"] != 0])
out.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("record", "missing", "exceptions", "development_gains", "jobs_ended_by_their_memory_cap", "failed_jobs")}, indent=1)[:6000]); print(len(rows), "of", len(KEYS), "deployments")
