""
import json, sys
from pathlib import Path
R = Path("records/revision/priced_results/out_rc3"); sys.path[:0] = ["records/revision/filling_networks", "records/revision/filling_networks/price/scripts"]
import fronts as Q
ACC, J = Q.A.ACC, json.loads; jobs = J((R / "jobs_fronts.json").read_text()); P = {j["id"]: J((R / f"fronts/{j['id']}.json").read_text()) for j in jobs}
def points(K, dev, parts, slots=(1,)):
    S, M = {}, {}
    for j in jobs:
        q = P[j["id"]]
        if j["N"] != 242 or j["B"] not in slots or q.get("error") or q.get("refusal"): continue
        rw = j["side"] == "rewrite"; v = q["k"].get(f"study|{dev if rw else 'undeclared'}|{K}")
        if not v or not v.get("t_us") or not v.get("e_uJ") or q["peak_B"] > 32768 and rw: continue
        if rw and (j["arch"] not in Q.POOL or ("wavefront_group_ends" in j["keys"]) and not parts): continue
        D = M if rw else S; a = j["arch"]
        for x, u in (("energy", v["e_uJ"][1]), ("time", v["t_us"][1])):
            if (a, x) not in D or u < D[a, x][0]: D[a, x] = (u, v["t_us"][1], v["e_uJ"][1], j["id"])
    return S, M
def intervals(S, M, x):
    ev = sorted([(u[0], "S", a) for (a, y), u in S.items() if y == x] + [(u[0], "M", a) for (a, y), u in M.items() if y == x]); best = {"S": None, "M": None}; out = []
    for u, side, a in ev:
        if best[side] is None or ACC[a] > ACC[best[side]] + 1e-9: best[side] = a
        else: continue
        s, m = best["S"], best["M"]; d = None if None in (s, m) else round(ACC[m] - ACC[s], 2)
        out.append(dict(from_=u, single=s and Q.name(s), single_acc=s and ACC[s], multi=m and Q.name(m), multi_acc=m and ACC[m], multi_minus_single=d))
    for a, b in zip(out, out[1:]): a["to"] = b["from_"]
    out[-1]["to"] = None; return out
def merged(iv):
    r = []
    for i in iv:
        w = "single" if i["multi_minus_single"] is None or i["multi_minus_single"] < 0 else "equal" if i["multi_minus_single"] == 0 else "multi"
        if i["multi_minus_single"] is None and i["single"] is None: w = "multi"
        if r and r[-1]["leader"] == w: r[-1]["to"] = i["to"]; r[-1]["lead_pp"].append(i["multi_minus_single"])
        else: r.append(dict(leader=w, from_=i["from_"], to=i["to"], lead_pp=[i["multi_minus_single"]]))
    return r
out = {}
for K in (64, 16, 1):
    for dev in ("one", "eight"):
        for parts in (False, True):
            S, M = points(K, dev, parts)
            for x in ("energy", "time"):
                iv = intervals(S, M, x); key = f"batch {K} | {dev} DRAM device{'s' if dev == 'eight' else ''} | {'any partition' if parts else 'group limit'} | {x}"; out[key] = dict(steps=iv, intervals=merged(iv))
                if K == 64 or dev == "one" and parts:
                    print("##", key)
                    for m in out[key]["intervals"]: print(f"   {m['leader']:6s} {m['from_']:.2f} to {m['to'] if m['to'] is None else round(m['to'], 2)}  lead (multi minus single, pp) {m['lead_pp']}")
S, M = points(64, "one", True); e = S["R10-s128_224_256_256", "energy"][0]; b = max((a for (a, x), u in M.items() if x == "energy" and u[0] <= e), key=lambda a: ACC[a]); G = json.loads(Path("records/revision/filling_networks/results.json").read_text())
out["at_the_energy_of_the_filling_ResNet-10"] = dict(energy_uJ=e, multi_pass_network=Q.name(b), its_energy_uJ=M[b, "energy"][0], seed0_gain_pp=round(ACC[b] - ACC["R10-s128_224_256_256"], 2)); print(out["at_the_energy_of_the_filling_ResNet-10"])
for dev in ("eight",):
    S, M = points(64, dev, True); b = max((a for (a, x), u in M.items() if x == "energy" and u[0] <= e), key=lambda a: ACC[a]); out["the same with eight devices"] = dict(multi_pass_network=Q.name(b), its_energy_uJ=M[b, "energy"][0], seed0_gain_pp=round(ACC[b] - ACC["R10-s128_224_256_256"], 2)); print(out["the same with eight devices"])
print([k for k in G][:30]); json.dump(out, open(sys.argv[1], "w"), indent=1)
json.dump(out["batch 64 | one DRAM device | any partition | energy"]["steps"], sys.stdout, indent=0)
