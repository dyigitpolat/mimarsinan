""
from ovtwo import *; f4 = lambda x: float(f"{x:.4g}"); ALL5 = dict(OCT); ALL5.update(C5)
def cell(a, side, K, ax): R = allp(a, side, K); return None if not R else ch(a, side, K)[0] if ax == "time" else min(R, key=lambda r: (r["energy_uJ"], r["time_us"]))
def build(S, acc, has):
    pan, eq = {}, {}
    for ax in ("time", "energy"):
        c = "time_us" if ax == "time" else "energy_uJ"; pan[ax] = dict(single={}, single_members={}, multi={}, multi_members={}); rows = lambda L: dict(x=[f4(r[c]) for r, _a in L], y=[round(acc(a), 3) for _r, a in L], network=[name(a) for _r, a in L], inputs_in_flight=[r["B"] for r, _a in L], plan=[r["plan"] for r, _a in L])
        for K in (64, 16, 1):
            Fr = {}
            for side, n, T in (("single", "single", members("single")), ("reload", "multi", S)):
                B = sorted(((r, a) for a in T if has(a) and (r := cell(a, side, K, ax))), key=lambda z: (z[0][c], -acc(z[1]))); fr, top = [], -1
                for r, a in B:
                    if acc(a) > top + 1e-9: fr.append((r, a)); top = acc(a)
                pan[ax][n][str(K)], pan[ax][n + "_members"][str(K)] = rows(fr), rows(B); Fr[n] = fr
            ev = sorted([(r[c], "single", acc(a)) for r, a in Fr["single"]] + [(r[c], "multi", acc(a)) for r, a in Fr["multi"]]); s = m = None; out = []
            for x, w, y in ev:
                if w == "single": s = y
                else: m = y
                d = None if None in (s, m) else round(m - s, 2); lead = "single" if m is None else "multi" if s is None else "equal" if abs(m - s) < 1e-9 else "multi" if m > s else "single"
                if out and out[-1]["leader"] == lead: out[-1]["multi_minus_single_pp"].append(d)
                else:
                    if out: out[-1]["to"] = f4(x)
                    out.append(dict(leader=lead, from_=f4(x), to=None, multi_minus_single_pp=[d]))
            eq[f"batch {K} | {ax}"] = out
    return pan, eq
O = dict(figure="fig_samearea, reloading with weight writes and DRAM transfers beside the computation", chip="242 cores, inter-pass buffer of 40,960 bytes, shared barriers", split="development", note="multi: reloading plans. A: 31 networks. B: also the 33 networks that fit, with a plan that reloads. single: 33 networks in one load. A network without a price with overlap has its price without", sources=dict(prices=str(F / "out/overlap/price"), tree="277753bdaf"))
for v, S in (("A", SETA), ("B", SETB)):
    for n, acc, has_ in (("seed_0", lambda a: A0[a] / 50, lambda a: True), ("five_seeds", lambda a: sum(ALL5[a]) / 250, lambda a: a in ALL5)): p, e = build(S, acc, has_); O[f"panels_{v}_{n}"], O[f"equal_cost_intervals_{v}_{n}"] = p, e
json.dump(O, open(F / "fronts_overlap.json", "w"), indent=1)
for k in O:
    if k.startswith("equal"): print(k); [print("  ", b, [(i["leader"], i["from_"], i["to"], min((d for d in i["multi_minus_single_pp"] if d is not None), default=None), max((d for d in i["multi_minus_single_pp"] if d is not None), default=None)) for i in v][-3:]) for b, v in O[k].items()]
