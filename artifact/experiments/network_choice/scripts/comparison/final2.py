""
from two import *; import time
PK = json.load(open(F / "picks2_declared.json")); f4 = lambda x: float(f"{x:.4g}"); mean = lambda a: sum(C5[a]) / 250; OUT = dict(declared={}, supplement={}, equal_accuracy={}, five_seed_counts=C5, october_counts=OCT, seed0_counts=A0)

ps = {}
for l in LIM:
    r, s = PK[f"reload|{l}"]["pick"], PK[f"single|{l}"]["pick"]; q = pr(C5[r], C5[s]); up = -pr(C5[s], C5[r])["lower_pp"]; br, bs = best(r, "reload"), best(s, "single"); ps[l] = q["p"]
    OUT["declared"][l] = dict(reload=name(r), single=name(s), seed0=[A0[r] / 50, A0[s] / 50], seed0_pp=(A0[r] - A0[s]) / 50, means=[mean(r), mean(s)], **q, upper_pp=up, time_us=[br.t0, bs.t0], energy_uJ=[br.e0, bs.e0], energy_ratio=br.e0 / bs.e0, reading="reloading more accurate" if q["lower_pp"] > 0 else "single load more accurate" if up < 0 else "no difference shown")
for l, h in holm(ps, .05).items(): OUT["declared"][l]["p_holm"] = h["p_holm"]

for l, v in LIM.items():
    b = {}
    for s in SIDE: c = [a for a in members(s) if a in C5 and round(best(a, s).t0, 2) <= v]; a = max(c, key=mean); b[s] = a
    q = pr(C5[b["reload"]], C5[b["single"]]); OUT["supplement"][l] = dict(reload=name(b["reload"]), single=name(b["single"]), means=[mean(b["reload"]), mean(b["single"])], **q, time_us=[best(b[s], s).t0 for s in ("reload", "single")], energy_uJ=[best(b[s], s).e0 for s in ("reload", "single")])

def fronts(ACC, has):
    pan, eq = {}, {}
    for ax in ("time", "energy"):
        c = lambda p: p.t0 if ax == "time" else p.e0; pan[ax] = dict(single={}, single_members={}, multi={}, multi_members={})
        rows = lambda L: dict(x=[f4(c(p)) for p in L], y=[round(ACC(p.arch), 3) for p in L], network=[name(p.arch) for p in L], inputs_in_flight=[p.B for p in L], plan=[p.id for p in L])
        for K in (64, 16, 1):
            Fr = {}
            for s, n in (("single", "single"), ("reload", "multi")):
                B = sorted((best(a, s, K, ax) for a in members(s, K) if has(a)), key=lambda p: (c(p), -ACC(p.arch))); fr, top = [], -1
                for p in B:
                    if ACC(p.arch) > top + 1e-9: fr.append(p); top = ACC(p.arch)
                pan[ax][n][str(K)], pan[ax][n + "_members"][str(K)] = rows(fr), rows(B); Fr[n] = fr
            ev = sorted([(c(p), "single", ACC(p.arch)) for p in Fr["single"]] + [(c(p), "multi", ACC(p.arch)) for p in Fr["multi"]]); s = m = None; out = []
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
p0, e0 = fronts(lambda a: A0[a] / 50, lambda a: True); ALL5 = dict(OCT); ALL5.update(C5); m5 = lambda a: sum(ALL5[a]) / 250; p5, e5 = fronts(m5, lambda a: a in ALL5)
ref = json.load(open(F / "fronts.json")); fo = {k: ref[k] for k in ("figure", "chip")}; fo.update(split="development; panels: seed 0, panels_five_seeds: mean of seeds 1 to 5 for the networks that have them", panels=p0, equal_cost_intervals=e0, panels_five_seeds=p5, equal_cost_intervals_five_seeds=e5, note="multi: reloading plans. Both sides hold shaped networks: single load 13 + 20, reloading 11 + 20", sources=dict(prices=[str(SHD / "out/b40/price"), str(F / "out/b40/price")], tree="4f90ac022e48e3a7e42f93deb940c2158bfdf733")); json.dump(fo, open(F / "fronts2.json", "w"), indent=1)

def reach(level, s, K, ax):
    c = [best(a, s, K, ax) for a in members(s, K) if a in ALL5 and m5(a) >= level - 1e-9]; return min(c, key=lambda p: p.t0 if ax == "time" else p.e0, default=None)
for K in (64, 16, 1):
    for ax in ("time", "energy"):
        L = [("level", v) for v in (70.0, 70.5, 71.0, 71.5)] + [("mean of " + n, y) for n, y in zip(p5[ax]["single"][str(K)]["network"], [m5(a) for a in sorted((a for a in members("single", K) if a in ALL5), key=m5) if name(a) in p5[ax]["single"][str(K)]["network"]])]; R = []
        for k, v in L:
            r, s = reach(v, "reload", K, ax), reach(v, "single", K, ax); R.append(dict(what=k, accuracy=round(v, 3), reload=r and dict(network=name(r.arch), mean=round(m5(r.arch), 2), time_us=r.t0, energy_uJ=r.e0), single=s and dict(network=name(s.arch), mean=round(m5(s.arch), 2), time_us=s.t0, energy_uJ=s.e0), time_ratio=r and s and r.t0 / s.t0, energy_ratio=r and s and r.e0 / s.e0))
        OUT["equal_accuracy"][f"batch {K} | {ax}"] = R
for n in ("fixed", "reopt"):
    if (F / f"out/robust_{n}.json").exists(): OUT[f"robust_{n}"] = json.load(open(F / f"out/robust_{n}.json"))
json.dump(OUT, open(F / "results2.json", "w"), indent=1)
if __name__ == "__main__":
    for w in ("declared", "supplement"):
        print("==", w)
        for l, d in OUT[w].items(): print(l, d["reload"], "-", d["single"], [round(x, 2) for x in d["means"]], d["d_images"], f"mean {d['mean_pp']:+.2f} SD {d['sd_pp']:.2f} lower {d['lower_pp']:+.2f} p {d['p']:.3g}", "holm", d.get("p_holm"), d.get("reading"), "seed0", d.get("seed0_pp"), "t", [round(x, 1) for x in d["time_us"]], "e", [round(x, 1) for x in d["energy_uJ"]])
    for t, e in (("seed 0", e0), ("five seeds", e5)):
        print("==", t); [print(k, [(i["leader"], i["from_"], i["to"], i["multi_minus_single_pp"]) for i in v]) for k, v in e.items()]
    for ax in ("time", "energy"): print("five-seed front", ax, {n: list(zip(p5[ax][n]["64"]["network"], p5[ax][n]["64"]["x"], p5[ax][n]["64"]["y"])) for n in ("single", "multi")})
    for k, R in OUT["equal_accuracy"].items():
        print("== equal accuracy", k)
        for r in R: print("  ", r["what"], r["accuracy"], "| reload", r["reload"] and (r["reload"]["network"], r["reload"]["mean"], round(r["reload"]["time_us"], 1), round(r["reload"]["energy_uJ"], 1)), "| single", r["single"] and (r["single"]["network"], r["single"]["mean"], round(r["single"]["time_us"], 1), round(r["single"]["energy_uJ"], 1)), "| ratio", r["time_ratio"] and round(r["time_ratio"], 2), r["energy_ratio"] and round(r["energy_ratio"], 2))
