""
from ovtwo import *; PK = json.load(open(F / "picks_overlap.json")); OUT = dict(picks=PK, comparison={}, supplement={}, equal_accuracy={}, leads={}, prices={})
mean = lambda a: sum(C5[a]) / 250
def comp(r, s, l, cr, cs):
    q = pr(C5[r], C5[s]); up = -pr(C5[s], C5[r])["lower_pp"]; return dict(reload=name(r), single=name(s), seed0=[A0[r] / 50, A0[s] / 50], seed0_pp=(A0[r] - A0[s]) / 50, means=[mean(r), mean(s)], **q, upper_pp=up, chosen=[cr, cs], reading="reloading more accurate" if q["lower_pp"] > 0 else "single load more accurate" if up < 0 else "no difference shown")
for v, S in (("A", SETA), ("B", SETB)):
    ps = {}
    for l, x in LIM.items():
        r, s = PK[f"{v}|{l}"]["pick"], PK[f"single|{l}"]["pick"]
        if r in C5: d = comp(r, s, l, ch(r, "reload", lim=x)[0], ch(s, "single", lim=x)[0]); OUT["comparison"][f"{v}|{l}"] = d; ps[l] = d["p"]; d["least"] = ch(r, "reload")[1]
        b = {}
        for side, T in (("reload", S), ("single", members("single"))): c = [a for a in T if a in C5 and allp(a, side) and round(least(a, side), 2) <= x]; b[side] = max(c, key=mean)
        OUT["supplement"][f"{v}|{l}"] = comp(b["reload"], b["single"], l, ch(b["reload"], "reload", lim=x)[0], ch(b["single"], "single", lim=x)[0])
    if len(ps) == 3:
        for l, h in holm(ps, .05).items(): OUT["comparison"][f"{v}|{l}"]["p_holm"] = h["p_holm"]
    for ax in ("time_us", "energy_uJ"):
        for K in (64, 16, 1):
            R = []
            for lv in (70.0, 70.5, 71.0, 71.5):
                e = {}
                for side, T in (("reload", S), ("single", members("single"))):
                    c = [(ch(a, side, K)[0] if ax == "time_us" else min(allp(a, side, K), key=lambda r: (r["energy_uJ"], r["time_us"])), a) for a in T if a in C5 and mean(a) >= lv - 1e-9 and allp(a, side, K)]; e[side] = min(c, key=lambda z: z[0][ax], default=None)
                f = lambda z: z and dict(network=name(z[1]), mean=round(mean(z[1]), 2), time_us=z[0]["time_us"], energy_uJ=z[0]["energy_uJ"]); r, s = f(e["reload"]), f(e["single"]); R.append(dict(level=lv, reload=r, single=s, time_ratio=r and s and r["time_us"] / s["time_us"], energy_ratio=r and s and r["energy_uJ"] / s["energy_uJ"]))
            OUT["equal_accuracy"][f"{v}|batch {K}|least {ax[:-3]}"] = R
    ev = sorted([(least(a, "reload"), "r", mean(a)) for a in S if a in C5 and allp(a, "reload")] + [(least(a, "single"), "s", mean(a)) for a in members("single") if a in C5]); m = dict(r=None, s=None); L = []
    for t, w, y in ev:
        if m[w] is None or y > m[w] + 1e-9: m[w] = y; None not in m.values() and L.append((round(t, 2), round(m["r"] - m["s"], 2)))
    OUT["leads"][v] = L
for a in SETB:
    for K in (64, 16, 1):
        c, l = ch(a, "reload", K)
        if c: OUT["prices"][f"{a}|{K}"] = dict(network=name(a), fits=a in members("single"), chosen=c, least_time=l, full_search=(F / f"out/overlap/plans_{a}_N242.json").exists(), without_overlap=(row(best(a, "reload", K)) if a in SETA else None))
if (F / "out/robust_overlap.json").exists(): OUT["robustness"] = json.load(open(F / "out/robust_overlap.json"))
json.dump(OUT, open(F / "results_overlap.json", "w"), indent=1)
for w in ("comparison", "supplement"):
    print("==", w)
    for k, d in OUT[w].items(): print(k, d["reload"], "-", d["single"], [round(x, 2) for x in d["means"]], "seed0 %+.2f" % d["seed0_pp"], d["d_images"], f"mean {d['mean_pp']:+.2f} SD {d['sd_pp']:.2f} lower {d['lower_pp']:+.2f} p {d['p']:.4f} holm {d.get('p_holm') and round(d['p_holm'], 4)}", d["reading"], [(round(c["time_us"], 2), round(c["energy_uJ"], 1)) for c in d["chosen"]], d.get("least") and (round(d["least"]["time_us"], 2), round(d["least"]["energy_uJ"], 1)))
for k, R in OUT["equal_accuracy"].items():
    if "batch 64" in k or "least time" in k: print("==", k); [print("  ", r["level"], r["reload"] and (r["reload"]["network"], r["reload"]["mean"], round(r["reload"]["time_us"], 1), round(r["reload"]["energy_uJ"], 1)), "|", r["single"] and (r["single"]["network"], r["single"]["mean"], round(r["single"]["time_us"], 1), round(r["single"]["energy_uJ"], 1)), "|", r["time_ratio"] and round(r["time_ratio"], 2), r["energy_ratio"] and round(r["energy_ratio"], 2)) for r in R]
print("leads", OUT["leads"])
