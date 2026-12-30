""
import json, glob; from pathlib import Path
from collect14 import PB, h
J = {}; o = json.load(open(PB / "out/ov/final_nets.json")); n = 0
for f in sorted(glob.glob(str(PB / "out/deepn/*.json"))):
    d = json.load(open(f)); a, b = d["arch"], int(round(d["barrier_ns"])); r = o[f"{b} ns|networks"][a]["ours"]; now = {"time": r["strict"]["t"], "energy": min(x["e"] for x in r.values())}
    for m, k in (("time", "t"), ("energy", "e"), ("edp", None)):
        for x in d["plans"][m][:3]:
            if x["t"] < now["time"] * 1.005: i = f"{a}_{b}_" + h([a, 242, x["keys"]]); J[i] = dict(id=i, arch=a, N=242, keys=x["keys"], ks=[64], bars=[b])
    y = d["plans"]["time"][0]; n += y["t"] < now["time"] * .9999; print(a, b, "now", round(now["time"], 2), r["strict"]["opt"] or ("stay" if r["strict"]["stay"] else "plain"), "new", round(y["t"], 2), f"{100 * (now['time'] / y['t'] - 1):.2f}%" if y["t"] < now["time"] else "-")
(PB / "out/p14/jobs_nets.json").write_text(json.dumps(list(J.values()))); print(len(J), "to price,", n, "faster")
