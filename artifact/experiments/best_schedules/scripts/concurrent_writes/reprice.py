""
import json, glob, random, sys; from pathlib import Path
SH = Path("records/refinement/barrier_elimination"); J = {j["id"]: j for f in glob.glob(str(SH / "out/b40/j_*.json")) for j in json.load(open(f))}
if sys.argv[1] == "jobs":
    T = json.load(open(SH / "table.json"))["designs"]; own = {b["plan"] for d in T.values() for b in d["batches"].values()}; rest = sorted(i for i in J if i not in own and (SH / f"out/b40/price/{i}.json").exists()); random.Random(30).shuffle(rest); pick = sorted(own) + rest[:80]; json.dump([J[i] for i in pick], open(sys.argv[2], "w")); print(len(own), len(pick))
else:
    eq = bad = 0
    for j in json.load(open(sys.argv[2])):
        a, b = (json.load(open(Path(d) / f"{j['id']}.json")) for d in (SH / "out/b40/price", sys.argv[3])); ka = {k: v for k, v in a["k"].items() if "@" not in k}; kb = {k: v for k, v in b["k"].items() if "@" not in k}
        same = all(json.dumps(ka[k], sort_keys=True) == json.dumps(kb.get(k), sort_keys=True) for k in ka) and set(ka) == set(kb) and a.get("peak_B") == b.get("peak_B"); eq += same; bad += not same
        if not same: print("DIFFERS", j["id"], [(k, [x for x in ka[k] if json.dumps(ka[k][x], sort_keys=True) != json.dumps(kb.get(k, {}).get(x), sort_keys=True)]) for k in ka][:2])
    print("plans", eq + bad, "equal", eq, "differ", bad)
