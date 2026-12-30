""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): from ovcd import *
need = {}
def add(r):
    i = f"{r['arch']}_N{r['N']}_b465_" + h([r["arch"], r["N"], r["keys"], 465]); j = need.setdefault(i, dict(id=i, arch=r["arch"], N=r["N"], keys=r["keys"], ks=[], bar=465)); j["ks"] = sorted(set(j["ks"]) | {r["K"]})
for (a, K), R in D.items():
    for cap in (242, 740):
        for m in ("time", "energy", "edp"):
            v = V[M[m]]; c = [r for r in R if r["N"] <= cap]; p = min((v(r) for r in c if r["priced"]), default=None)
            for r in c:
                if not r["priced"] and p is not None and v(r) < p / 1.01: add(r)
(PB / "out/ov/jobs_cdnear.json").write_text(json.dumps(list(need.values()))); print(len(need), "plans")
