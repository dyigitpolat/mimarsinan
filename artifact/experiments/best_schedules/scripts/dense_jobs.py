""
import json, hashlib, ovjobs
from ovjobs import PB, J, add
A, NEW = {}, (30, 60, 300, 380, 550, 700, 1000, 1400)
for b in NEW:
    for r in json.load(open(PB / f"out/ov/bar/w100_{b}.json"))["rows"]:
        for x in r["K"]["64"]["ours"].values(): add("R18-w100", r["N"], 64, x, b)
    for r in json.load(open(PB / f"out/bar/w100x_{b}.json"))["rows"]:
        if r["N"] not in (242, 740): continue
        for s in ("ours|ext", "exact partition|lit", "ours, no layer stays|ext"):
            for m in ("time", "energy"):
                for x in r["K"]["64"][s][m][:1]: i = f"R18-w100_N{r['N']}_b{b}_" + hashlib.sha256(json.dumps(x["keys"], sort_keys=True).encode()).hexdigest()[:10]; A[i] = dict(id=i, arch="R18-w100", N=r["N"], keys=x["keys"], ks=[64], bar=b)
json.dump(list(J.values()), open(PB / "out/ov/jobs_dense.json", "w")); json.dump(list(A.values()), open(PB / "out/bar_dense_jobs.json", "w")); print(len(J), len(A))
