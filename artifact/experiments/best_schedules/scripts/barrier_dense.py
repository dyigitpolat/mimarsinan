""
import sys; sys.argv = [sys.argv[0], "none"]
from ovfinal import *
BARS = (0, 10, 30, 60, 113, 200, 300, 380, 465, 550, 700, 1000, 1400, 2000); old = J("out/ov/final_bar.json"); out = {}; r4 = lambda x: float(f"{x:.13g}")
for N in (242, 740):
    P = []
    for b in BARS:
        OV = {r["N"]: r["K"] for r in J("out/ov/p1.json" if b == 465 else f"out/ov/bar/w100_{b}.json")["rows"]}; PL = {r["N"]: r["K"] for r in J("out/sel_b.json" if b == 465 else f"out/bar/w100x_{b}.json")["rows"]}
        T = joined("R18-w100", N, 64, OV[N]["64"], PL[N]["64"], b); s = {k: choose(T[k]) for k in ("ours", "S1", "S2")}; a, p, q = (s[k]["strict"] for k in ("ours", "S1", "S2")); assert a["priced"] and s["ours"]["energy"]["priced"], (b, N)
        g = min(p["t"], q["t"]) / a["t"]; P.append(dict(barrier_ns=b, ours_us=r4(a["t"]), every_pass_us=r4(p["t"]), every_sample_us=r4(q["t"]), better="every pass" if p["t"] < q["t"] else "every sample", gain_in_time=r4(g), gain_over_every_pass=r4(p["t"] / a["t"]), gain_over_every_sample=r4(q["t"] / a["t"]), ours_energy_uJ=r4(a["e"]), gain_in_energy=r4(min(s["S1"]["energy"]["e"], s["S2"]["energy"]["e"]) / s["ours"]["energy"]["e"]), products_per_barrier=a["D"], overlapping_inputs=a["B"], layers_that_stay=a["stay"], overlap=a["opt"]))
    c = next((x, y) for x, y in zip(P, P[1:]) if x["better"] == "every pass" and y["better"] == "every sample"); d = [x["every_pass_us"] - x["every_sample_us"] for x in c]; f = d[0] / (d[0] - d[1]); at = c[0]["barrier_ns"] + f * (c[1]["barrier_ns"] - c[0]["barrier_ns"]); li = lambda k: c[0][k] + f * (c[1][k] - c[0][k]); L = [x["gain_in_time"] for x in P if 113 <= x["barrier_ns"] <= 465]; top = max(P, key=lambda x: x["gain_in_time"])
    import cross14; test = {k: cross14.slope_test([(x["barrier_ns"], x[k]) for x in P])[0] for k in ("ours_us", "every_pass_us", "every_sample_us")}; assert max(test.values()) <= 1e-6, test
    out[f"{N} cores"] = dict(slope_test=dict(passed=True, largest_relative_increase=test), points=P, published_schedules_cross=dict(barrier_ns=r4(at), published_us=r4(li("every_sample_us")), ours_us=r4(li("ours_us")), gain=r4(li("every_sample_us") / li("ours_us")), how="linear interpolation between the two neighbouring points"), highest_point=dict(barrier_ns=top["barrier_ns"], gain=top["gain_in_time"]), over_113_to_465_ns=dict(least=min(L), greatest=max(L)))
(PB / "barrier_dense.json").write_text(json.dumps(dict(what="full-width ResNet-18, batch 64, time per inference in us, overlap allowed on both sides, both sides searched and chosen again at every barrier", source="ours: prices of the toolchain; every pass and every sample: our estimates", **out), indent=1))
for N, o in out.items():
    print(N, {k: v for k, v in o.items() if k != "points"})
    for x in o["points"]: print("  ", x["barrier_ns"], x["ours_us"], x["every_pass_us"], x["every_sample_us"], x["better"], x["gain_in_time"], "energy", x["gain_in_energy"], f"B{x['overlapping_inputs']} D{x['products_per_barrier']} stay{x['layers_that_stay']} {x['overlap']}")
