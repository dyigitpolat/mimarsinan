""
import json, sys, time
from pathlib import Path
OUT, DEST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); R = OUT / "rows"; ARRAYS = {"M": 256, "L": 576}
ORDER = ("layerwise", "greedy", "genetic", "exact", "stationary"); NAME = dict(layerwise="Layer by layer", greedy="Greedy partition", genetic="COMPASS's partition search", exact="Ours, exact partition", stationary="Ours, stationary layers")
rd = lambda p: json.loads(p.read_text()) if p.exists() else None
plans = {(p["net"], p["chip"], p["B"]): p for p in (rd(f) for f in sorted(R.glob("plan_*.json")))}
problems, prices, states = [], {}, set()
def resolve(kind, net, chip, B, n):
    r = rd(R / f"{kind}_{net}_{chip}_{B}_{n}.json")
    if r is None: return None
    states.add((r["code"]["commit"], r["code"]["programs_sha256"][:16]))
    return resolve(kind, net, chip, B, r["same_as"]) if "same_as" in r else r
cells = sorted(plans, key=lambda c: (c[0], -"LM".index(c[1]), c[2]))
for c in cells:
    for n in ORDER:
        r = resolve("price", *c, n)
        if r is None: continue
        if r.get("refusal") or not (r["check"]["passes"] and r["check"]["written"]): problems.append(f"{c} {n}: {r.get('refusal') or r['check']}"); continue
        prices[(*c, n)] = r
rate = lambda k, reading="host": prices[k]["readings"][reading]["per_s"]
expected = [("r18", c, B) for c in "ML" for B in (1, 16, 64)] + [("vgg", c, B) for c in "ML" for B in (1, 16)]
missing = [f"{' '.join(map(str, c))} {n}" for c in expected for n in ORDER if (*c, n) not in prices]
if missing: problems.append(f"{len(missing)} of {len(expected) * len(ORDER)} prices are missing: " + ", ".join(missing[:8]))
full = [c for c in cells if all((*c, n) in prices for n in ORDER)]; table, tie, gain, slices = {}, {}, {}, {}
for c in full:
    p = plans[c]; table[" ".join(map(str, c))] = {n: dict(host=rate((*c, n)), chip=rate((*c, n), "chip"), host_8_devices=rate((*c, n), "host, 8 DRAM devices"), host_without_dram_time=rate((*c, n), "host, DRAM time and idle power off"), chip_without_dram_time=rate((*c, n), "chip, DRAM time and idle power off"),
                              energy_mj=prices[(*c, n)]["readings"]["host"]["energy_mj"], passes=p["planners"][n]["passes"], stationary=p["planners"][n]["stationary"]) for n in ORDER}
    tie[" ".join(map(str, c))] = rate((*c, "exact")) / rate((*c, "genetic")); gain[" ".join(map(str, c))] = dict(host=rate((*c, "stationary")) / rate((*c, "genetic")), chip=rate((*c, "stationary"), "chip") / rate((*c, "genetic"), "chip"))
    seeds = p["genetic_seeds_us"]; off = {n: prices[(*c, n)]["readings"]["host"]["us"] - p["planners"][n]["us"] for n in ORDER}
    if max(off.values()) - min(off.values()) > 1e-6 * max(off.values()): problems.append(f"{c}: the time beside the plan is not one constant: {off}")
    o = off["exact"]; oc = prices[(*c, "exact")]["readings"]["chip"]["us"] - p["planners"]["exact"]["us"]
    if "slices" in p:
        s = p["slices"]; slices[" ".join(map(str, c))] = {k: dict(host=1e6 / (s[v] + o), chip=1e6 / (s[v] + oc)) for k, v in (("search, median seed", "genetic_median_us"), ("search, best seed", "genetic_best_us"), ("exact", "exact_us"))}
        slices[" ".join(map(str, c))]["our plan of whole layers over the search"] = dict(median=rate((*c, "exact")) * (s["genetic_median_us"] + o) / 1e6, best=rate((*c, "exact")) * (s["genetic_best_us"] + o) / 1e6, median_chip=rate((*c, "exact"), "chip") * (s["genetic_median_us"] + oc) / 1e6, best_chip=rate((*c, "exact"), "chip") * (s["genetic_best_us"] + oc) / 1e6)
        if abs(s["whole_layer_check_us"] - p["planners"]["exact"]["us"]) > 1e-9 * s["whole_layer_check_us"]: problems.append(f"{c}: the slice model does not give the plan of whole layers")
    if not all(abs(v / p["planners"]["genetic"]["us"] - 1) < 1e-9 for v in seeds): problems.append(f"NOTE {c}: the eight seeds of the search differ: {min(seeds):.2f} to {max(seeds):.2f} us")
builds = {}
for f in sorted(R.glob("build_*.json")):
    r = rd(f); b = r if "same_as" not in r else rd(R / (f.name.rsplit("_", 1)[0] + f"_{r['same_as']}.json")); states.add((r["code"]["commit"], r["code"]["programs_sha256"][:16])); builds[f.stem[6:]] = None if b is None else dict(same_as=r.get("same_as"), verified=b.get("verified"), refusal=b.get("refusal"), passes=b.get("passes"), outputs=b.get("outputs"), for_every_input=(b.get("strict_check") or {}).get("for_every_input"), equal=b.get("equal"), wall_s=b.get("wall_s"), peak_gb=b.get("peak_gb"))
if not (builds.get("r18_L_2_stationary") or {}).get("verified"): problems.append("the program of batch 2 is not verified")
steps = {s: rd(R / f"step_r18_M_16_{s}.json") for s in ("base", "copies", "pipeline")}
problems += [f"step {s} is missing" for s, v in steps.items() if not (v and v.get("readings"))]
rows18 = [("r18", c, B) for c in "ML" for B in (1, 16, 64)]; slots = {}
fmt = lambda v: f"{v:,.0f}"; pct = lambda v: f"{100 * v:.1f}"
for s, n in (("base", "f4-base"), ("copies", "f4-copies"), ("pipeline", "f4-pipe")):
    if steps[s] and steps[s].get("readings"): slots[n] = dict(value=fmt(steps[s]["readings"]["host"]["per_s"]), chip_only=fmt(steps[s]["readings"]["chip"]["per_s"]), chip_only_without_dram_time=fmt(steps[s]["readings"]["chip, DRAM time and idle power off"]["per_s"]), file=f"step_r18_M_16_{s}.json")
if all(c in full for c in rows18):
    slots["f4-table"] = {NAME[n]: [fmt(rate((*c, n))) for c in rows18] for n in ORDER}
    built = {c: all((builds.get(f"r18_{c}_1_{n}") or {}).get("verified") for n in ORDER) for c in "ML"}; slots["f5-large"] = "576"
    t = [tie[" ".join(map(str, c))] for c in rows18]; worst, best = min(t), max(t); fine = [slices[" ".join(map(str, c))]["our plan of whole layers over the search"] for c in rows18]
    lose = 1 / min(v["best"] for v in fine) - 1; lose_mid = 1 / min(v["median"] for v in fine) - 1
    if worst < 1 - 1e-9: slots["f4-tie"] = f"PLANNER DEFECT: the exact partition is slower than the search in a cell ({worst:.4f}). Nothing is printed."; problems.append("exact below genetic")
    else:
        slots["f4-tie"] = ("With cuts between whole layers, our exact partition and COMPASS's partition search take equal time in all six cases." if best < 1.0005 else f"With cuts between whole layers, our exact partition is never slower than COMPASS's partition search, and it is at most {pct(best - 1)}\\% faster.") + (
            "" if lose < 0.0005 else f" COMPASS can also cut inside a layer, which our toolchain does not do, and its best of eight searches is then up to {pct(lose)}\\% faster than our plan.")
    r = prices[("r18", "L", 1, "genetic")]["readings"]; m = prices[("r18", "M", 1, "genetic")]["readings"]
    slots["f4-load"] = dict(value=f"{100 * r['host']['write_us'] / r['host']['us']:.0f}\\%", what="COMPASS's partition, 576 arrays, batch 1, share of the time with the host", chip_only=f"{100 * r['chip']['write_us'] / r['chip']['us']:.0f}\\%", on_256_arrays=f"{100 * m['host']['write_us'] / m['host']['us']:.0f}\\%")
    g = {c: gain[" ".join(map(str, c))]["host"] for c in rows18}; large = [g[("r18", "L", B)] for B in (1, 16, 64)]; vgg = [gain[" ".join(map(str, c))]["host"] for c in full if c[0] == "vgg"]; top = max(g, key=g.get)
    slots["f5-stationary"] = dict(on_the_largest_chip_by_batch={B: round(v, 3) for B, v in zip((1, 16, 64), large)}, on_the_middle_chip_by_batch={B: round(g[("r18", "M", B)], 3) for B in (1, 16, 64)}, vgg16=[round(v, 3) for v in vgg],
        text=(f"Layers that stay on the chip therefore make our schedule {large[0]:.2f} times faster than COMPASS's partition on its largest chip at batch 1, and at most {max(large[1:]):.2f} times at batches 16 and 64." if large[0] >= 1.05 else "Layers that stay on the chip add less than 5\\% on COMPASS's largest chip."))
    others = max([v for c, v in g.items() if c != top] + vgg)
    slots["compass-abstract"] = (f"our schedule of ResNet-18 at batch {top[2]} reaches {g[top]:.2f}$\\times$ the throughput of the partition search of the state-of-the-art work COMPASS on its {'largest' if top[1] == 'L' else 'middle'} chip, and at most {others:.2f}$\\times$ in the other cases" if g[top] >= 1.05 else "our partition is as fast as the search of the state-of-the-art work COMPASS")
    slots["_every_printed_plan_of_batch_1_is_built_and_verified"] = built
    if not all(built.values()): problems.append("a row of batch 1 has no verified program: " + str({k: (v or {}).get("verified") for k, v in builds.items()}))
if len(states) > 1: problems.append(f"rows of {len(states)} code states")
record = all(rd(f).get("record") is True for k in ("plan", "price", "step", "build") for f in R.glob(f"{k}_*.json"))
if not record: problems.append("NOT OF RECORD: rows of a smoke")
out = dict(format="f4-slots/1", record=record, written=time.strftime("%F %T"), states=sorted(states), problems=problems, slots=slots, table=table, exact_over_search=tie, stationary_over_search=gain, slices_of_a_layer=slices, builds=builds, steps={k: None if v is None else v.get("readings") for k, v in steps.items()}, setting="study_compass, one DDR4 device (time and idle power), 1 MiB buffer, Jetson-class host with its link, nominal constants, random weights of seed 0")
DEST.parent.mkdir(parents=True, exist_ok=True); DEST.write_text(json.dumps(out, indent=1, default=str))
print(f"{'inferences per second, with host (chip only)':46s}" + "".join(f"{n:>22s}" for n in ORDER) + "   stationary/search")
for c in full: print(f"{c[0]:4s} {ARRAYS[c[1]]:4d} arrays, batch {c[2]:3d}{'':22s}" + "".join(f"{rate((*c, n)):12.1f} ({rate((*c, n), 'chip'):7.1f})" for n in ORDER) + f"   {gain[' '.join(map(str, c))]['host']:.3f}")
print(json.dumps(slots, indent=1)); print("slices of a layer:", json.dumps(slices, indent=0)[:3000]); print("builds:", json.dumps(builds)[:3000]); print("PROBLEMS" if problems else "no problem", *problems, sep="\n  ")
