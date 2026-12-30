""
import sys, json, glob; from mkjobs import *
J, seen = [], set()
for a in ("R18-w071", "R18-w100"):
    n = Net(a)
    for f in sorted(glob.glob(str(OV / f"out/estimate_{a}_m*.json"))) + [str(OV / f"out/refined2_{a}_K64.json")]:
        d = json.load(open(f)); rows = [("", d["batch 64|WT"])] if isinstance(d, dict) else [(f"_{i}", v) for i, v in enumerate(d)]
        for x, v in rows:
            k = keys(n, v["sel"], v["B"], v["D"], "WT"); s = json.dumps([a, k], sort_keys=True)
            if s in seen: continue
            seen.add(s); J.append(dict(id=f"f_{a}_{Path(f).stem.split('_')[-1]}{x}", arch=a, N=242, B=v["B"], D=v["D"], side="rewrite", keys=k, src=[], estimate=None, at=64))
json.dump(J, open(sys.argv[1], "w")); print(len(J), [j["id"] for j in J])
