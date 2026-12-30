""
from ovtwo import *; T6 = F / "out/t6"; N0 = [8e3 / 91, 465.0, 1e3 / 2912]
SIX = [("R10-s128_128_256_256", "single"), ("R18-s64_128_168_176", "single"), ("R10-s128_224_256_256", "single"), ("R10-w100", "reload"), ("R18-s56_112_192_384", "reload"), ("R18-w100", "reload")]
OLDJ = {x["id"]: x for z in list((SHD / "out/b40").glob("j_*.json")) + list((F / "out/b40").glob("j_*.json")) for x in json.load(open(z))}
def keysof(pid): return (JOBS.get(pid) or OLDJ[pid])["keys"], (JOBS.get(pid) or OLDJ[pid])["B"]
def mk(pid, a, side, ks, pts, N=242, tag="n"): k, B = keysof(pid); return dict(id=f"{tag}_{pid}", arch=a, N=N, side="once" if side == "single" else "rewrite", keys=k, B=B, ks=[x for x in ks if x % B == 0], points=pts)
def read(d):
    ""
    o = {}
    for f in Path(d).glob("*.json"):
        q = json.loads(f.read_text())
        if q.get("error") or q.get("refusal"): print("refused", f.name, str(q.get("error") or q.get("refusal"))[:100]); continue
        for k, v in q["k"].items():
            if v.get("t_us") and v.get("e_uJ") and not v.get("refused"): _c, st, K = k.split("|"); s, b, w = (round(float(x), 6) for x in st.split("@")[1:]); o.setdefault((q["arch"], q["side"]), []).append(dict(plan=q["id"], K=int(K), step=s, barrier=b, write=w, time_us=v["t_us"][1], energy_uJ=v["e_uJ"][1], B=q["B"], N=q["N"], loads=v["written"], cell=v, keys=q["keys"], peak=q.get("peak_B")))
    return o
def rule(R): l = min(R, key=lambda r: (r["time_us"], r["energy_uJ"])); return min((r for r in R if r["time_us"] <= 1.005 * l["time_us"]), key=lambda r: (r["energy_uJ"], r["time_us"])), l
def chunks(J, path, n=4):
    C = []
    for a in sorted({j["arch"] for j in J}): q = [j["id"] for j in J if j["arch"] == a]; m = max(1, round(len(q) / n)); C += [q[i::m] for i in range(m)]
    open(path, "w").write("\n".join(",".join(c) for c in C) + "\n")
