""
import sys; sys.argv = [sys.argv[0], "R18-w100", "none", "none", "1", "none"]
from pick2 import *
N, K = 242, 64; J_ = lambda p: json.load(open(PB_ / p)); PB_ = Path("records/refinement/best_schedules"); n = net("R18-w100", N); wt = watts(N); lane = n.lane_us(N) + LINK; e0 = n.base_energy()
ref = s2(n, N, K); T = [d for d in s2.__defaults__ if isinstance(d, dict) and (n.arch, n.digest, N, K) in d][0][n.arch, n.digest, N, K]
def every_sample(ok):
    ""
    U = {ab: [r for r in rows if ok(ab, r)] for ab, rows in T.items()}; U = {ab: r for ab, r in U.items() if r}; P = []
    for mu in MUS:
        tt = {ab: min((J(mu, r[0], r[1] + wt * r[0]), i) for i, r in enumerate(rows)) for ab, rows in U.items()}; r = dp(tt, n.nl)
        if r: G = [(a, b, U[a, b][tt[a, b][1]]) for a, b in r[1]]; t = sum(x[0] for _a, _b, x in G) + lane; P.append(dict(t=t, e=sum(x[1] for _a, _b, x in G) + e0 + wt * t, loads=len(G), passes=sum(x[3] for _a, _b, x in G), barriers=sum(x[4] for _a, _b, x in G), kept_B=sum(x[6] for _a, _b, x in G)))
    return dict(time=min(P, key=lambda p: (p["t"], p["e"])), energy=min(P, key=lambda p: (p["e"], p["t"])))
one = lambda ab, r: ab[1] - ab[0] == 1 and (r[2] is None or max(r[2]) == 1); single = lambda ab, r: ab[1] - ab[0] == 1; any_ = lambda ab, r: True
S2 = [every_sample(f) for f in (one, single, any_)]; old = J_("out/steps.json"); q1 = J_("out/ov/final_p1.json"); st, en = q1["batch 64|strict|242 cores"], q1["batch 64|energy|242 cores"]
chk = lambda a, b: abs(a / b - 1) < 1e-9; assert chk(S2[0]["time"]["t"], old[7]["best"]["time"]["t"]) and chk(S2[2]["time"]["t"], old[9]["best"]["time"]["t"]) and chk(S2[2]["energy"]["e"], old[9]["best"]["energy"]["e"])
def s1(i): b = old[i]["best"]; f = lambda m: dict(time_us=b[m]["priced_time_us"], energy_uJ=b[m]["priced_energy_uJ"], passes=b[m]["passes"], barriers=b[m]["barriers"], overlapping_inputs=b[m]["B"], source="price of the toolchain"); return dict(least_time=f("time"), least_energy=f("energy"))
g2 = lambda d: {("least_time" if m == "time" else "least_energy"): dict(time_us=d[m]["t"], energy_uJ=d[m]["e"], passes=d[m]["passes"], barriers=d[m]["barriers"], bytes_over_dram=d[m]["kept_B"], loads=d[m]["loads"], source="our estimate") for m in ("time", "energy")}
rec = lambda r, src: dict(time_us=r["t"], energy_uJ=r["e"], passes=r["passes"], barriers=r["barriers"], overlapping_inputs=r.get("B"), products_per_barrier=r.get("D"), source=src)
steps = [("One copy of each kernel, layer by layer", s1(0), g2(S2[0]), None), ("+ layer copies", s1(1), g2(S2[1]), None), ("+ layers that share a load and run as a pipeline", s1(2), g2(S2[2]), None),
         ("+ overlapping inputs", s1(3), g2(S2[2]), "Changes only the schedule with a barrier after every pass. With a barrier after every sample, the layers of a pipeline always compute different samples, so the value of the step before stands."),
         ("+ writes and transfers beside the computation", dict(least_time=rec(st["rows"]["S1"], "our estimate"), least_energy=rec(en["rows"]["S1"], "our estimate")), dict(least_time=rec(st["rows"]["S2"], "our estimate"), least_energy=rec(en["rows"]["S2"], "our estimate")), None)]
out = []; best = [1e18, 1e18]
for name, a, b, note in steps:
    t = min((a["least_time"]["time_us"], "every pass"), (b["least_time"]["time_us"], "every sample")); e = min((a["least_energy"]["energy_uJ"], "every pass"), (b["least_energy"]["energy_uJ"], "every sample")); et = (a if t[1] == "every pass" else b)["least_time"]["energy_uJ"]
    out.append(dict(step=name, origin="published", barrier_after_every_pass=a, barrier_after_every_sample=b, better=dict(time_us=t[0], time_from=t[1], energy_of_that_plan_uJ=et, least_energy_uJ=e[0], least_energy_from=e[1]), **({"note": note} if note else {})))
o = old[5]["best"]; out.append(dict(step="+ shared barriers", origin="ours", ours=dict(least_time=rec(st["ours"], "price of the toolchain"), least_energy=rec(en["ours"], "price of the toolchain")), better=dict(time_us=st["ours"]["t"], energy_of_that_plan_uJ=st["ours"]["e"], least_energy_uJ=en["ours"]["e"]), note="With writes and transfers beside the computation. The plan of least energy within 0.5% of the least time takes 83.63 us and 157.69 uJ.", without_overlap=dict(time_us=o["time"]["priced_time_us"], energy_of_that_plan_uJ=o["time"]["priced_energy_uJ"], least_energy_uJ=o["energy"]["priced_energy_uJ"])))
(PB_ / "steps_both.json").write_text(json.dumps(dict(what="full-width ResNet-18, 242 cores, batch 64, barrier 465 ns, per inference", one_load_per_batch="Every partition is loaded once per batch in all steps, also with a barrier after every pass and one input at a time.", steps=out), indent=1, default=float))
for x in out:
    if "ours" in x: print(x["step"], x["better"], x["without_overlap"]); continue
    f = lambda d: f"{d['least_time']['time_us']:.1f} us {d['least_time']['energy_uJ']:.1f} uJ, least {d['least_energy']['energy_uJ']:.1f} uJ"; print(f"{x['step']:50s} | pass {f(x['barrier_after_every_pass'])} | sample {f(x['barrier_after_every_sample'])} | better {x['better']}")
