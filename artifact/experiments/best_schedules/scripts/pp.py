""
from plib import *
jobs = {j["id"]: j for j in json.load(open(sys.argv[1]))}; D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True); P = {}
for i in sys.argv[3].split(","):
    f = D / f"{i}.json"
    j = jobs[i]; a = j["arch"]
    if f.exists():
        have = [int(k) for k in json.loads(f.read_text()).get("k", {})]
        if set(j["ks"]) <= set(have) or json.loads(f.read_text()).get("refusal"): continue
        j["ks"] = sorted(set(j["ks"]) | set(have))
    if a not in P: P.clear(); P[a] = PX(a)
    r = P[a].one(j["keys"], j["N"], tuple(j["ks"]), row=j.get("row", "shared"), bar=j.get("bar")); r.update(id=i, arch=a, N=j["N"], keys=j["keys"]); t = f.with_suffix(".tmp"); t.write_text(json.dumps(r, default=str)); t.rename(f); show(i, r)
