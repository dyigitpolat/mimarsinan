""
import json, re; SH = "records/refinement/barrier_elimination/"; J = lambda f: json.load(open(SH + f)); T = J("table.json")["designs"]; MP = J("map.json"); C = J("cores.json"); D = J("draws.json")["pairs"]; F = J("fronts.json"); OT = J("out/other_chips2.json"); kept = J("out/kept.json")
S = open("records/paper/numbers_rework.tex").read(); old = dict(re.findall(r"\\numkey\{(\w+)\}\{(.*?)\}\{", S)); c = lambda n, K=64: T[n]["batches"][str(K)]; sg = lambda x, n=3: float(f"{x:.{n}g}"); V = {}
def put(k, v, note=""): V[k] = dict(old=old.get(k), new=v, note=note)
N = dict(samehalf="half", samefill="fill", sametwo="x07", samefull="x1", once="big")
for k, n in N.items():
    put(k + "passes", f"{c(n)['passes']:,.0f}, {c(n)['writing_passes_per_batch']}", "passes per inference, writing passes per batch, plan of batch 64")
    for K, w in ((64, "sixtyfour"), (16, "sixteen"), (1, "one")): put(f"{k}time{w}", sg(c(n, K)["time_us"] / 1e3), "ms"); put(f"{k}energy{w}", sg(c(n, K)["energy_uJ"]), "uJ")
r = c("x1")["ratio_to_ResNet10"]; put("gaintime", round(r["time"], 2)); put("gainenergy", round(r["energy"], 2)); put("gainidle", round(r["energy_with_host_idle"], 2)); r = c("x07")["ratio_to_ResNet10"]; put("gainenergytwo", round(r["energy"], 2)); V["(text) time ratio of width 1/sqrt2"] = dict(old="0.31", new=round(r["time"], 2), note="batch 64")
put("onceenergyratio", round(c("big")["energy_uJ"] / c("x1")["energy_uJ"], 2)); put("sametwokept", sg(kept["x07"]["batch64_MB"], 2), "MB"); put("samefullkept", sg(kept["x1"]["batch64_MB"], 2), "MB")
G = MP["maps"]["x1|batch 64|best"]["write_time_of_equal_speed"]["465 ns"]; put("writeport", round(G, 2), "ns per byte, full width, best plan at each write time"); V["(new) write time of equal speed, width 1/sqrt2"] = dict(old=None, new=round(MP["maps"]["x07|batch 64|best"]["write_time_of_equal_speed"]["465 ns"], 2), note="ns per byte")
b = {}
for v in OT.values():
    k = v["k"].get("g22|host|64")
    if k and k["t_us"]: b.setdefault(v["arch"], []).append((k["t_us"], k["e_uJ"], v["why"]))
t = next(x for x in b["R18-w100"] if "x1|64" in x[2]); f = next(x for x in b["R10-s128_224_256_256"] if "fill|64" in x[2]); put("genericratio", round(t[0] / f[0], 1), f"energy ratio {t[1] / f[1]:.1f}, plans of the table")
x = D["batch 64 | x1 over fill | shared by both designs"]; put("drawstime", f"{x['time_ratio_5_50_95'][0]:.2f} to {x['time_ratio_5_50_95'][2]:.2f}"); put("drawsenergy", f"{x['energy_ratio_5_50_95'][0]:.1f} to {x['energy_ratio_5_50_95'][2]:.1f}"); put("drawsfaster", f"{100 * x['share_faster']:.0f}%")
for n in ("x1", "x07"): V[f"(text) barrier 100 to 2,000 ns, time ratio of {n}"] = {f"batch {K}": [round(MP["maps"][f"{n}|batch {K}|fixed"]["ratio_at_nominal_write"][z], 2) for z in ("100 ns", "465 ns", "2000 ns")] for K in (64, 16)}
p = C["R18-w100|169|batch 64"]; V["(text) 73 fewer cores"] = dict(old="0.48 times the time, 1.6 times the energy", new=[round(v, 2) for v in p["to_ResNet10"]], note="169 cores")
V["(text) a batch of 64 returns after"] = dict(old="12 and 14 ms", new=[round(64 * c(n)["time_us"] / 1e3, 1) for n in ("x07", "x1")], note="ms, width 1/sqrt2 and full width")
V["matchedone, matchedfull, matchedsmall (energy, batch 64)"] = dict(old=[old.get(k) for k in ("matchedone", "matchedfull", "matchedsmall")], new=F["equal_cost_intervals"]["batch 64 | energy"], note="uJ: who is more accurate at equal energy, from the new fronts"); V["matchedtime (time, batch 1)"] = dict(old=old.get("matchedtime"), new=F["equal_cost_intervals"]["batch 1 | time"], note="us")
V["(new) at equal time, batch 64 and 16"] = {k: F["equal_cost_intervals"][f"{k} | time"] for k in ("batch 64", "batch 16")}
json.dump(V, open(SH + "values.json", "w"), indent=1)
for k, v in V.items(): print(k, v)
