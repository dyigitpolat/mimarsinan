""
import json, glob, sys; SH = "records/refinement/barrier_elimination/"; Q = json.load(open(SH + f"clock/points_{sys.argv[1]}.json")); PR = {}
for f in glob.glob(SH + "clock/price_" + sys.argv[1] + "/*.json"):
    d = json.load(open(f)); assert not d.get("error") and not d.get("refusal"), f
    for k, v in d["k"].items(): _c, st, K = k.split("|"); _s, s, b, w = st.split("@"); assert v.get("t_us"), (f, k, v.get("refusal") or v.get("refused")); PR[d["id"], int(K), round(float(s), 9), round(float(b), 9), round(float(w), 9)] = (v["t_us"][1], v["e_uJ"][1], d["keys"].get("products_per_barrier", 1), d["B"], v["passes"] / d["B"])
W0 = round(1e3 / 2912, 9); N = dict(fill="ResNet-10 (128, 224, 256, 256)", near="ResNet-18 (64, 128, 128, 256)", x07="ResNet-18 x1/sqrt2", x1="ResNet-18 x1"); worst = 0; val = {}
for k, r in Q["points"].items():
    n, role, K, s, b, w = k.split("|"); q = PR[r["job"], int(K), float(s), float(b), float(w)]; val[n, role, int(K), float(s), float(b), float(w)] = dict(time_us=q[0], energy_uJ=q[1], products_per_barrier=q[2], overlapping_inputs=q[3], passes=q[4], plan=r["job"])
    if r["closed_form_us"]: worst = max(worst, abs(q[0] / r["closed_form_us"] - 1))
O = dict(what="time per inference over the time of one step (8 clock cycles), chip of the table with a 40 KB buffer, one DRAM device; reading a: only the step changes, reading b: the write port follows the clock (32 bytes per cycle) down to the 0.222 ns per byte of the DRAM device", nominal_step_ns=8 / 91e6 * 1e9, prices="toolchain, commit 4f90ac02", closed_form_largest_difference=worst, energy_per_MAC="constant 158.7 fJ at every clock", curves={}, equal_speed={})
pts = sorted({(s, b, w) for (n, role, K, s, b, w) in val if role == "best"}, reverse=True)
for K in (64, 16):
    for rd, bar in (("a", 465.0), ("b", 465.0), ("b", 100.0), ("b", 2000.0)):
        P = [(s, b, w) for s, b, w in pts if b == bar and (w == W0 if rd == "a" else abs(w - max(s / 256, 2 / 9)) < 1e-6)]
        for role in ("best", "table"):
            C = dict(step_ns=[p[0] for p in P], clock_MHz=[8e3 / p[0] for p in P], write_ns_per_byte=[p[2] for p in P], time_us={N[n]: [val[(n, role, K, *p)]["time_us"] for p in P] for n in N}, plan={N[n]: [val[(n, role, K, *p)]["plan"] for p in P] for n in N})
            for m in ("x07", "x1"): C[f"ratio_of_{N[m]}"] = {f"to_{N[o]}": [val[(m, role, K, *p)]["time_us"] / val[(o, role, K, *p)]["time_us"] for p in P] for o in ("fill", "near")}
            O["curves"][f"batch {K} | reading {rd} | barrier {bar:.0f} ns | {role} plans"] = C
            print(f"batch {K} {rd} {bar:.0f} {role}"); [print("  %6.2f" % p[0], " ".join("%s %.1f" % (n, val[(n, role, K, *p)]["time_us"]) for n in N), "| x07 %.2f %.2f | x1 %.2f %.2f" % tuple(val[(m, role, K, *p)]["time_us"] / val[(o, role, K, *p)]["time_us"] for m in ("x07", "x1") for o in ("fill", "near"))) for p in P]
for k, e in Q["equal"].items():
    m, o, K, rd, bar = k.split("|"); r = dict(e)
    if e["step_ns"]:
        kk = [x for x in val if x[1] == f"equal {m} {o}" and x[2] == int(K.split()[1]) and x[4] == float(bar) and abs(x[3] - e["step_ns"]) < 1e-6 and abs(x[5] - e["write_ns"]) < 1e-6]; t = {x[0]: val[x]["time_us"] for x in kk}; r["ratio_by_the_toolchain_there"] = t[m] / t[o]; r["clock_MHz"] = 8e3 / e["step_ns"]
    O["equal_speed"][f"{N[m]} against {N[o]} | {K} | reading {rd} | barrier {bar} ns"] = r; print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
O["crossings"] = [dict(design=N[m], against=N[o], batch=int(K.split()[1]), reading=rd, barrier_ns=float(bar), step_ns=None if not e["step_ns"] else round(e["step_ns"], 2), clock_MHz=None if not e["step_ns"] else round(8e3 / e["step_ns"], 1), meaning=("the design is slower below this step time (above this clock)" if e["step_ns"] else e["why"])) for k, e in Q["equal"].items() for m, o, K, rd, bar in [k.split("|")]]
F8 = {}
for f in glob.glob(SH + "clock/price_eight/*.json"):
    d = json.load(open(f))
    for k, v in d["k"].items():
        s_, b_ = (float(z) for z in k.split("@")[1:3]); c = O["curves"][f"batch 64 | reading b | barrier {b_:.0f} ns | best plans"]; i = min(range(len(c["step_ns"])), key=lambda i: abs(c["step_ns"][i] - s_)); m = "x07" if d["arch"] == "R18-w071" else "x1"; F8.setdefault(f"barrier {b_:.0f} ns", {}).setdefault(N[m], []).append(dict(step_ns=c["step_ns"][i], time_us=v["t_us"][1], energy_uJ=v["e_uJ"][1], **{f"to_{N[o]}": v["t_us"][1] / c["time_us"][N[o]][i] for o in ("fill", "near")}))
for q in F8.values():
    for l in q.values(): l.sort(key=lambda r: -r["step_ns"])
O["eight_DRAM_devices"] = dict(what="batch 64, reading b with eight DRAM devices (36 GB/s, write port limited at 0.028 ns per byte), plans chosen for one device, so an upper limit of the time", curves=F8)
M_ = json.load(open(SH + "clock/mac_prices.json")); O["energy_per_MAC_prices"] = {f"{float(e) * 1e3 + .01:.0f} fJ": {f"batch {K}": {N[n]: dict(energy_uJ=r["energy_uJ"], to_ResNet10=r["energy_uJ"] / q["fill"]["energy_uJ"], to_near=r["energy_uJ"] / q["near"]["energy_uJ"]) for n, r in q.items()} for K, q in v.items()} for e, v in M_.items()}
json.dump(O, open(SH + "clock.json", "w"), indent=1); print("closed form against the toolchain", worst, "prices", len(PR))
