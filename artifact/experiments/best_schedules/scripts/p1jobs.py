""
import json, sys, hashlib
S = json.load(open(sys.argv[1])); R = {r["N"]: r for r in S["rows"]}; jobs = {}; arch = S["arch"]
def add(rec, N, K, tag, row="shared"):
    k = rec["keys"] if rec else {}; key = json.dumps([arch, N, k, row], sort_keys=True); i = f"{arch}_N{N}_" + hashlib.sha256(key.encode()).hexdigest()[:10]; j = jobs.setdefault(i, dict(id=i, arch=arch, N=N, keys=k, ks=[], row=row, tags=[]))
    if K not in j["ks"]: j["ks"].append(K); j["ks"].sort()
    j["tags"].append(tag); return i
m2 = dict(time=lambda x, A: x["t"], energy=lambda x, A: x["e"], edp=lambda x, A: x["t"] * x["e"], adp=lambda x, A: x["t"] * A)
def best(side, metric, K, among=None):
    ""
    key = "time" if metric == "adp" else metric; o = []
    for N, r in R.items():
        if among and N not in among: continue
        q = r["K"].get(str(K), {}).get(side); x = q and q.get(key); x = x[0] if isinstance(x, list) and x else x
        if x: o.append((m2[metric](x, r["area"]), N, x))
    return sorted(o, key=lambda v: v[:2])
SIDES = ("ours|ext", "ours, no layer stays|ext", "ours|old", "exact partition|lit", "compass|lit", "greedy|lit", "layer|lit", "compass|ext", "greedy|ext", "layer|ext", "compass|old", "greedy|old", "layer|old"); S2_ = ("S2", "S2 greedy", "S2 layer")
if __name__ == "__main__":
    pick = {}; KS_ = [int(k) for k in (sys.argv[3] if len(sys.argv) > 3 else "64,1").split(",")]; CURVE = len(sys.argv) <= 4
    for K in KS_:
        for metric in ("time", "energy", "edp", "adp"):
            b = best("ours|ext", metric, K); pick[f"{metric}|{K}"] = b[0][1]; key = "time" if metric == "adp" else metric
            for _v, N, x in b[:3]:
                for x in R[N]["K"][str(K)]["ours|ext"][key]: add(x, N, K, f"ours|{metric}|top")
            for s in SIDES[1:] + S2_:
                o = best(s, metric, K)
                if s not in S2_ and o: add(o[0][2], o[0][1], K, f"{s}|{metric}|own chip")
        pick[f"area|{K}"] = min(R)
        for metric in ("time", "energy", "edp", "adp", "area"):
            for N in {pick[f"{metric}|{K}"], 242}:
                add(None, N, K, "unrolled", row="unrolled")
                for key in ("time", "energy", "edp"):
                    for s in SIDES:
                        q = R[N]["K"][str(K)].get(s)
                        for x in (q or {}).get(key, []): add(x, N, K, f"{s}|{key}|N {N}")
        for N in (R if CURVE else ()):
            for key in ("time", "energy", "edp"): add(R[N]["K"][str(K)]["ours|ext"][key][0], N, K, f"curve|{key}")
    for j in jobs.values():
        if j["row"] == "unrolled": j["keys"] = {"split_wide_layers": True} if j["N"] < 160 else {}
    L = sorted(jobs.values(), key=lambda j: ("curve" in j["tags"][0], j["id"])); json.dump(L, open(sys.argv[2], "w")); print(len(L), "plans", pick)
    for K in KS_:
        for metric in ("time", "energy", "edp", "adp"): N = pick[f"{metric}|{K}"]; key = "time" if metric == "adp" else metric; print(K, metric, "N", N, {s: [round(m2[metric](x, R[N]["area"]), 1) for x in [(lambda q: q[0] if isinstance(q, list) else q)(R[N]["K"][str(K)][s][key])]][0] for s in SIDES + S2_ if R[N]["K"][str(K)].get(s) and R[N]["K"][str(K)][s].get(key)}, "own", {s: (b[0][1], round(b[0][0], 1)) for s in SIDES + S2_ if (b := best(s, metric, K))})
