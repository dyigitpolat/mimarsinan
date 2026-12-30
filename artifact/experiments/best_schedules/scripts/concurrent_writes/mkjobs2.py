""
import sys, json; from mkjobs import *
J = []
for spec in sys.argv[3:]:
    f, a, K = spec.split(":"); n = Net(a)
    for i, v in enumerate(json.load(open(f))): J.append(dict(id=f"{sys.argv[2]}_{a}_K{K}_{i}", arch=a, N=242, B=v["B"], D=v["D"], side="rewrite", keys=keys(n, v["sel"], v["B"], v["D"], "WT"), src=[], estimate=v["time_us"], at=int(K)))
json.dump(J, open(sys.argv[1], "w")); print([(j["id"], round(j["estimate"], 2)) for j in J])
