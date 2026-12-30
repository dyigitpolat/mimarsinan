""
import json, sys, hashlib
J = {}
for b in (0, 10, 113, 200, 2000):
    for r in json.load(open(f"out/bar/w100x_{b}.json"))["rows"]:
        if r["N"] not in map(int, sys.argv[1].split(",")): continue
        for s in ("ours|ext", "exact partition|lit", "ours, no layer stays|ext"):
            for m in ("time", "energy"):
                for x in r["K"]["64"][s][m][:1]: i = f"R18-w100_N{r['N']}_b{b}_" + hashlib.sha256(json.dumps(x["keys"], sort_keys=True).encode()).hexdigest()[:10]; J[i] = dict(id=i, arch="R18-w100", N=r["N"], keys=x["keys"], ks=[64], bar=b)
json.dump(list(J.values()), open("out/bar_jobs.json", "w")); print(len(J))
