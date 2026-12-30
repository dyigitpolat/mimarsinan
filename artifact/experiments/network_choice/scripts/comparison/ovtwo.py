""
import re; from two import *; import plan as PLN
OP = {}; JOBS = {}
for f in list((F / "out/overlap").glob("jobs_*_N242.json")) + list((F / "out/overlap/step1").glob("jobs_*_N242.json")):
    for j in json.load(open(f)): JOBS[j["id"]] = j
for f in (F / "out/overlap/price").glob("*.json"):
    q = json.loads(f.read_text()); j = JOBS.get(q["id"])
    if not j or q.get("error") or q.get("refusal"): continue
    for k, v in q["k"].items():
        c, st, K = k.split("|")
        if st == "one" and v.get("t_us") and v.get("e_uJ") and not v.get("refused"): OP.setdefault((q["arch"], int(K)), []).append(dict(plan=q["id"], time_us=v["t_us"][1], energy_uJ=v["e_uJ"][1], B=q["B"], D=j["D"], overlap=True, loads=v["written"]))
row = lambda p: dict(plan=p.id, time_us=p.t0, energy_uJ=p.e0, B=p.B, overlap=False, loads=p.written)
def allp(a, side, K=64): return [row(p) for p in plans(a, side, K)] + (OP.get((a, K), []) if side == "reload" else [])
def ch(a, side, K=64, lim=None):
    ""
    R = allp(a, side, K)
    if not R: return None, None
    l = min(R, key=lambda r: (r["time_us"], r["energy_uJ"])); near = [r for r in R if r["time_us"] <= 1.005 * l["time_us"] and (lim is None or round(r["time_us"], 2) <= lim or round(l["time_us"], 2) > lim)]; return min(near, key=lambda r: (r["energy_uJ"], r["time_us"])), l
SETA = members("reload"); SETB = sorted(set(SETA) | set(members("single"))); has = lambda a, K=64: (a, K) in OP
EST = {m[1]: float(m[2]) + PLN.lane(m[1][:3], chan(m[1])) + PLN.LINK for l in open(F / "logs/ov1.log") for m in [re.match(r"(\S+) 242 batch 64 plans \d+ least time ([\d.]+)", l)] if m}
least = lambda a, side: ch(a, side)[1]["time_us"]
def opick(S, side, lim): return min((a for a in S if allp(a, side) and round(least(a, side), 2) <= lim), key=lambda a: (-A0[a], least(a, side)), default=None)
if __name__ == "__main__":
    out = {}
    for a in sorted(SETB, key=lambda a: -A0[a]):
        c, l = ch(a, "reload"); s = best(a, "single") if a in members("single") else None; e = EST.get(a)
        print(f"{A0[a]} {a:24s}", (f"chosen {c['time_us']:6.2f} us {c['energy_uJ']:6.1f} uJ least {l['time_us']:6.2f} {l['energy_uJ']:6.1f} loads {c['loads']}" + ("" if has(a) else " (no overlap price)")) if c else "no price", f"step 1 {e:.2f}" if e else "", f"single {s.t0:.2f} {s.e0:.1f}" if s else "", "five" if a in C5 else "")
    for v, S in (("A", SETA), ("B", SETB), ("single", members("single"))):
        side = "single" if v == "single" else "reload"
        for l, x in LIM.items():
            a = opick(S, side, x); near = [b for b in S if allp(b, side) and round(least(b, side), 2) <= x and A0[b] >= A0[a] - 25 and b != a]; c, q = ch(a, side, lim=x); risk = [(b, A0[b], round(EST.get(b, 0), 1)) for b in S if side == "reload" and not has(b) and A0[b] >= A0[a] - 25 and EST.get(b, 0) <= 1.05 * x]
            out[f"{v}|{l}"] = dict(pick=a, count=A0[a], chosen=c, least=q, near=near, near_without_seeds=[b for b in near if b not in C5], unpriced_that_could_matter=risk); print(v, l, name(a), A0[a] / 50, round(c["time_us"], 2), round(c["energy_uJ"], 1), "five" if a in C5 else "no seeds", "near", [(b, A0[b], "5" if b in C5 else "-") for b in near], "unpriced", risk)
    json.dump(out, open(F / "picks_overlap.json", "w"), indent=1)
