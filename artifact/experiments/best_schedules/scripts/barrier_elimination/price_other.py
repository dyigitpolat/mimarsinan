""
import price as M, json, sys
from pathlib import Path
SH = Path("records/refinement/barrier_elimination"); T = json.load(open(SH / "table.json"))["designs"]; J = {j["id"]: j for f in (SH / "out/b40").glob("j_*.json") for j in json.load(open(f))}; ids = {}
for n in ("fill", "near", "half", "x07", "x1"):
    for K in ("64", "16", "1"): ids.setdefault(T[n]["batches"][K]["plan"], []).append(f"{n}|{K}")
for i, j in J.items():
    if j["arch"] in ("R18-w071", "R18-w100") and j["side"] == "rewrite" and j["N"] == 242 and any(w[2] == 80.0 and w[3] < 1 for w in j["wins"]): ids.setdefault(i, []).append("slow writes")
out = {}; P = {}
for i, why in sorted(ids.items(), key=lambda x: J[x[0]]["arch"]):
    j = J[i]; a = j["arch"]
    if a not in P: P.clear(); P[a] = M.PB(a)
    q = P[a].price(j["keys"], [("g22", "host")] + ([("study", "eight")] if j["side"] == "rewrite" else []), cores=j["N"], ks=[k for k in (1, 16, 64) if k % j["B"] == 0], budget=3000.0)
    out[i] = dict(arch=a, why=why, error=q.get("error") or q.get("refusal"), k={k: dict(t_us=v.get("t_us") and v["t_us"][1], e_uJ=v.get("e_uJ") and v["e_uJ"][1], refused=v.get("refused") or v.get("refusal")) for k, v in q["k"].items()}); print(i, why, out[i]["error"], {k: (v["t_us"] and round(v["t_us"], 1), v["e_uJ"] and round(v["e_uJ"], 1)) for k, v in out[i]["k"].items()}, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=0)
