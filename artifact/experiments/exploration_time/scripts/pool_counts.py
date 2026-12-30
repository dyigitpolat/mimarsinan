""
import json, collections
from pathlib import Path
T = Path(__file__).resolve().parent.parent; J = lambda p: json.loads(Path(p).read_text())
RA = Path("records/06_build/headline_v46"); members = J(RA / "headline_rules.json")["members"]; nets = collections.Counter(m["arch"] for m in members)
S = collections.defaultdict(lambda: collections.defaultdict(set)); PT = collections.defaultdict(collections.Counter); RQ = collections.defaultdict(collections.Counter); bad = []
for r in J(T / "out/pool_requests.json"):
    f = T / f"out/pool/{r['id']}.json"
    if not f.exists(): bad.append((r["id"], "missing")); continue
    o = J(f)
    if not o.get("digest"): bad.append((r["id"], r["arch"], r["searches"], o.get("refusal") or o.get("error"))); continue
    if not o["as_searched"]: bad.append((r["id"], r["arch"], r["searches"], "passes", o["passes"], r["expect_passes"]))
    for s in set(r["searches"]) | {"both"}: S[r["arch"]][s].add((r["axons"], r["neurons"], o["digest"])); RQ[r["arch"]][s] += 1; PT[r["arch"]][s] += r["points"]
own = {r["id"]: r for r in J(T / "out/requests.json")}
for q in J(T / "out/distinct.json"):
    for i in q["requests"]:
        for s in own[i]["src"]:
            k = "codesign" if s.startswith("codesign") else "equal area" if s.startswith("equal area") else None
            if k:
                for t in (k, "both"): S["R18-w100"][t].add((q["axons"], q["neurons"], q["digest"]))
rows = [dict(arch=a, networks_of_the_pool=nets.get(a, 0), shaped=a not in nets, **{f"plans, {s}": len(v[s]) for s in ("codesign", "equal area", "both")}) for a, v in sorted(S.items())]
pool = [r for r in rows if not r["shaped"]]; shaped = [r for r in rows if r["shaped"]]
out = dict(rows=rows, pool_networks=sum(nets.values()), architectures=len(nets), shaped_networks=len(shaped), accuracy_measurements=sum(nets.values()) + len(shaped),
    plans_by_structure=dict(pool=sum(r["plans, both"] for r in pool), shaped=sum(r["plans, both"] for r in shaped), codesign=sum(r["plans, codesign"] for r in rows), equal_area=sum(r["plans, equal area"] for r in rows)),
    plans_of_a_network=dict(codesign=sum(r["plans, codesign"] * r["networks_of_the_pool"] for r in pool), equal_area=sum(r["plans, equal area"] * (r["networks_of_the_pool"] or 1) for r in rows), both=sum(r["plans, both"] * (r["networks_of_the_pool"] or 1) for r in rows)), exceptions=bad)
(T / "out/pool_counts.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k not in ("rows",)}, indent=0)[:2500]); [print(r) for r in rows]
