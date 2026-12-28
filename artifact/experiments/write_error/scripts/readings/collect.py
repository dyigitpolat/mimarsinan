""
import json, math, sys, time
from pathlib import Path
import numpy as np
OUT, JOBS, DEST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]); R = OUT / "rows"
spec = json.loads(JOBS.with_name(JOBS.stem + "_groups.json").read_text()); wanted = {j["id"]: (g, j) for g in spec["groups"].values() for j in g["jobs"]}
rd = lambda i: (lambda p: json.loads(p.read_text()) if p.exists() else None)(R / f"{i.replace(':', '__')}.json"); rows, problems, missing, states = {}, [], [], set()
for i, (g, j) in wanted.items():
    r = rd(i)
    if r is None or r["key"] != j["key"]: missing.append((g["stage"], i)); continue
    if not r["sound"]: problems.append(f"UNSOUND {i}: CPU repeat {r['repeat_on_cpu']}, off the grid {r['off_grid_sums']}"); continue
    if r["inputs"]["drive"] != "signed": problems.append(f"{i}: inputs driven by {r['inputs']}")
    rows[i] = r; states.add((r["code"]["commit"], r["code"]["programs_sha256"][:16]))
problems += [f"no row for {i}" for s, i in missing if s < 2]
COMP = {f.stem[len("compare__"):].replace("__", ":"): json.loads(f.read_text()) for f in sorted(R.glob("compare__*.json"))}
nets = list(dict.fromkeys(g["net"] for g in spec["groups"].values())); CURVE = dict(neurram="NeuRRAM", hermes_64="HERMES-64"); near = lambda a, b: math.hypot(a, b)
ONE_S, TENTH = "neurram_aged_1s", "neurram_aged"; KEEP = ("mean", "se", "sd", "sd_interval95", "least", "percentiles_5_50_95", "deployments")
short = lambda r, *k: None if r is None else {x: r[x] for x in (k or ("mean", "se"))}
def per_load(i):
    ""
    r = rows.get(i)
    if r is None or not r.get("correct_per_image_file") or not Path(r["correct_per_image_file"]).exists(): return None
    ok = np.unpackbits(np.load(r["correct_per_image_file"]), axis=1)[:, :r["images"]].astype(float); return ok.reshape(-1, r["images_per_load"]).mean(1) * 100 if r["spec"]["kind"] == "M" else ok.mean(1) * 100
def paired(i, k):
    ""
    a, b = per_load(i), per_load(k)
    if a is None or b is None or len(a) != len(b): return None
    d = a - b; return dict(difference=float(d.mean()), se=float(d.std(ddof=1) / len(d) ** 0.5), loads=len(d))
def apart(a, b): return None if a is None or b is None else dict(difference=a["mean"] - b["mean"], se=near(a["se"], b["se"]))
values, figure, slots, control = {}, [], {}, {}
for n in nets:
    z = {k.rsplit(":", 1)[1]: r for k, r in rows.items() if k.startswith(f"Z:{n}:")}; ideal = {p: r["correct"][0] for p, r in z.items()}
    if len({r["outputs_sha256"][0] for r in z.values()}) > 1: problems.append(f"{n}: with zero error the plans do not give equal outputs")
    if any(r.get("differing_from_the_frozen_record") for r in z.values()): problems.append(f"{n}: a plan differs from the frozen record at zero error")
    val = dict(network=next((r["net"] for r in z.values()), None), ideal_correct=ideal, ideal=None if not ideal else 100 * next(iter(ideal.values())) / 5000, driven_codes=next((r["inputs"]["signed_codes"] for r in z.values()), None), curves={}, zero_error_against_training_code={p: r.get("training_code") for p, r in z.items()})
    (control if n.startswith("control") else values)[n] = val
    for c in CURVE:
        m, s, s0 = rows.get(f"M:{n}:{c}:B5L"), rows.get(f"S:{n}:{c}:B5L"), rows.get(f"S:{n}:{c}:B0")
        if m is None: continue
        q = val["curves"][c] = dict(one_copy=short(m, "mean", "se", "loads"), one_copy_spread=None if s is None else short(s, *KEEP), copy_per_position=None if s0 is None else short(s0, *KEEP))
        if s0 is not None: q["more_copies"] = apart(s0, m)
        e = rows.get(f"M:{n}:{c}:first:B5L")
        if e is not None: q["exact_first_layer"] = dict(**short(e), gain=paired(f"M:{n}:{c}:first:B5L", f"M:{n}:{c}:B5L"), share_of_the_loss=(e["mean"] - m["mean"]) / (val["ideal"] - m["mean"]))
        if n.startswith("tuned"): q["gain_over_as_trained"] = paired(f"M:{n}:{c}:B5L", "M:" + {"0": "deployed"}.get(n[-1], f"as_trained.s{n[-1]}") + f":{c}:B5L")
        if n.startswith("control"): q["gain_over_as_trained"] = paired(f"M:{n}:{c}:B5L", f"M:deployed:{c}:B5L"); continue
        for k, r in rows.items():
            f = k.split(":")
            if f[0] in "MS" and len(f) == 4 and f[1] == n and f[2] == c and f[3] != "B3" and (f[0] == "M" or r["program"]["copies"] == "each position"):
                figure.append(dict(network=n, curve=c, written_copies=r["program"]["copies"], plan=f[3], size=r["program"]["size"], passes=r["passes"], writing_passes=r["writing_passes"], mean=r["mean"], se=r["se"], sd_between_deployments=r.get("sd"), reading=f[0], loads=r["loads"], ideal=val["ideal"], converters=r["converters"], cell_ages=r["cell_ages"]))
        q["one_copy_plans"] = {f["plan"]: dict(writing_passes=f["writing_passes"], difference_to_B5L=f["mean"] - m["mean"], se=near(f["se"], m["se"]) if f["plan"] != "B5L" else 0.0) for f in figure if f["network"] == n and f["curve"] == c and f["reading"] == "M"}
    if rows.get(f"M:{n}:{ONE_S}:B5L"):
        S0 = rows.get(f"S:{n}:neurram:B0"); g = val["ageing"] = dict(law="rewritten tiles 1 s after their write, stationary tiles one day after it")
        for p in ("B5L", "B5m"):
            a, d = rows.get(f"M:{n}:{ONE_S}:{p}"), rows.get(f"M:{n}:neurram:{p}")
            if a: g[p] = dict(copies="one", stationary_cells=a["stationary_cells"], rewritten_cells=a["rewritten_cells"], one_second=short(a), one_day=short(d), rise=paired(f"M:{n}:{ONE_S}:{p}", f"M:{n}:neurram:{p}") if d else None, tenth_of_a_second=short(rows.get(f"M:{n}:{TENTH}:{p}")))
        a, d = rows.get(f"S:{n}:{ONE_S}:B3"), rows.get(f"S:{n}:neurram:B3")
        if a: g["B3"] = dict(copies="each position", stationary_cells=a["stationary_cells"], rewritten_cells=a["rewritten_cells"], one_second=short(a), one_day=short(d), rise=paired(f"S:{n}:{ONE_S}:B3", f"S:{n}:neurram:B3") if d else None, tenth_of_a_second=short(rows.get(f"S:{n}:{TENTH}:B3")))
        if S0: g["B0"] = dict(copies="each position", stationary_cells=S0["stationary_cells"], rewritten_cells=0, one_second=short(S0), one_day=short(S0), rise=dict(difference=0.0, se=0.0), note="every tile is stationary: the one-day reading is the aged one")
        if S0 and "B5L" in g: g["rewriting_plan_against_the_single_pass_plan"] = dict(B5L=apart(g["B5L"]["one_second"], g["B0"]["one_day"]), B3=apart(g["B3"]["one_second"], g["B0"]["one_day"]) if "B3" in g else None)
    val["coupled"] = {k.split(":", 1)[1]: dict(compared=c["compared_outputs"], differing=c["differing_outputs"], plans=[(p["plan"], p["passes"], p["writing_passes"], p["differing_per_draw"], p["comparable"][:7] != "REFUSED") for p in c["plans"]], accuracy=c["plans"][0]["accuracy"]) for k, c in COMP.items() if k.split(":")[0] == n}
    for k, c in val["coupled"].items():
        if not all(p[4] for p in c["plans"]): problems.append(f"{n} {k}: a pair of plans is not comparable")
problems += [f"no comparison of the coupled runs for {n} on {c}" for n, v in values.items() for c in v["curves"] if f"{c}:0" not in v["coupled"]]
plain, tuned = [n for n in values if not n.startswith("tuned")], {c: [n for n in values if n.startswith(f"tuned.{c}.")] for c in CURVE}; one = lambda x: f"{x:.1f}"
def over(ns, get):
    ""
    v = [get(values[n]) for n in ns]; v = [x for x in v if x is not None]
    if not v: return None
    m = [x["mean"] if isinstance(x, dict) and "mean" in x else x["difference"] if isinstance(x, dict) else x for x in v]; e = [x.get("se") or 0.0 if isinstance(x, dict) else 0.0 for x in v]
    return dict(mean=float(np.mean(m)), se_of_the_draws=float(np.sqrt(np.sum(np.square(e))) / len(e)), sd_between_seeds=float(np.std(m, ddof=1)) if len(m) > 1 else None, seeds=[round(x, 3) for x in m], se_each=[round(x, 3) for x in e])
at = lambda c, *path: (lambda v: next((x for x in [_dig(v["curves"].get(c), path)]), None))
def _dig(d, path):
    for p in path: d = None if d is None else d.get(p)
    return d
O = dict(ideal_as_trained=over(plain, lambda v: v["ideal"]), chips={}, ageing={})
for c in CURVE:
    O["chips"][c] = {k: {"one copy": over(ns, at(c, "one_copy")), "SD between deployments, one copy": over(ns, at(c, "one_copy_spread", "sd")), "copy per position": over(ns, at(c, "copy_per_position")), "SD between deployments, copy per position": over(ns, at(c, "copy_per_position", "sd")), "more copies": over(ns, at(c, "more_copies")),
                         "gain over as trained": over(ns, at(c, "gain_over_as_trained")), "ideal": over(ns, lambda v: v["ideal"])} for k, ns in (("as trained", plain), ("tuned", tuned[c]))}
for p in ("B5L", "B5m", "B3", "B0"): O["ageing"][p] = {k: over(plain, lambda v, k=k: _dig(v.get("ageing"), (p, k))) for k in ("one_second", "one_day", "rise")}
O["ageing"]["B5L against B0"] = over(plain, lambda v: _dig(v.get("ageing"), ("rewriting_plan_against_the_single_pass_plan", "B5L"))); O["ageing"]["B3 against B0"] = over(plain, lambda v: _dig(v.get("ageing"), ("rewriting_plan_against_the_single_pass_plan", "B3")))
three = lambda x: x is not None and len(x["seeds"]) == 3
Q = {c: O["chips"][c]["as trained"] for c in CURVE}; T = {c: O["chips"][c]["tuned"] for c in CURVE}
if all(three(Q[c]["one copy"]) for c in CURVE):
    fall = min(O["ideal_as_trained"]["seeds"][k] - Q[c]["one copy"]["seeds"][k] - 2 * Q[c]["one copy"]["se_each"][k] for c in CURVE for k in range(3)) > 0
    slots["n5-loss"] = (f"The error costs accuracy: with signed inputs and exact ADCs, ResNet-18 keeps {one(Q['neurram']['one copy']['mean'])}\\% on NeuRRAM one day after programming and {one(Q['hermes_64']['one copy']['mean'])}\\% on HERMES-64, against {one(O['ideal_as_trained']['mean'])}\\% on ideal arrays (development images, three training seeds)."
                        if fall else "NOT PRINTED: on at least one chip and seed the loss is below two standard errors")
if all(three(Q[c]["more copies"]) for c in CURVE):
    def move(c):
        x = Q[c]["more copies"]; sign = {0 if abs(d) < 2 * e else (1 if d > 0 else -1) for d, e in zip(x["seeds"], x["se_each"])}; size = sorted(abs(d) for d in x["seeds"])
        if len(sign) == 1 and 0 not in sign: return f"{'rises' if sign == {1} else 'falls'} by {one(size[0])} to {one(size[-1])}\\,pp"
        return "does not change measurably" if sign == {0} else f"changes by between ${min(x['seeds']):+.1f}$ and ${max(x['seeds']):+.1f}$\\,pp, depending on the training seed,"
    sd1, sd0 = {c: Q[c]["SD between deployments, one copy"] for c in CURVE}, {c: Q[c]["SD between deployments, copy per position"] for c in CURVE}
    slots["n5-copies"] = (f"At equal cell age, a written copy for every output position changes the mean: it {move('neurram')} on NeuRRAM and {move('hermes_64')} on HERMES-64." + (f" The standard deviation between deployments shrinks from {one(sd1['neurram']['mean'])}\\,pp and {one(sd1['hermes_64']['mean'])}\\,pp to {one(sd0['neurram']['mean'])}\\,pp and {one(sd0['hermes_64']['mean'])}\\,pp."
                          if all(b < a for c in CURVE for a, b in zip(sd1[c]["seeds"], sd0[c]["seeds"])) else ""))
cp = [(n, k, c) for n, v in values.items() for k, c in v["coupled"].items()]
if cp:
    n_, d_ = sum(c["compared"] for *_, c in cp), sum(c["differing"] for *_, c in cp); clean = d_ == 0 and all(p[4] for *_, c in cp for p in c["plans"]); exact = sum(c["compared"] for _, k, c in cp if k.endswith(":0"))
    slots["n5-passes"] = (f"At equal cell age, the number of passes does not add to this loss among deployment plans that hold the same copies of each kernel, and with the same error draws all {n_:,} compared outputs are equal." if clean else f"CLAIM NOT PRINTED: {d_:,} of {n_:,} outputs differ between plans with the same error draws.")
    slots["n5-passes_detail"] = dict(compared=n_, of_them_with_exact_converters=exact, differing=d_, comparisons=len(cp), draws=sum(len(c["accuracy"]) for *_, c in cp), networks=sorted({n for n, *_ in cp}), plans_passes_writing_passes=sorted({(p[0], p[1], p[2]) for *_, c in cp for p in c["plans"]}), pool="the average pool is exact in every plan of the coupled runs (no error, no converter)")
if all(three(T[c]["one copy"]) for c in CURVE):
    slots["n6-tuned"] = (f"Fine-tuning with the error raises the accuracy to {one(T['neurram']['one copy']['mean'])}\\% and {one(T['hermes_64']['one copy']['mean'])}\\% with one copy of each kernel, and the standard deviation between deployments falls to {one(T['neurram']['SD between deployments, one copy']['mean'])}\\,pp and {one(T['hermes_64']['SD between deployments, one copy']['mean'])}\\,pp. "
                         f"On ideal arrays, the fine-tuned networks reach {one(T['neurram']['ideal']['mean'])}\\% and {one(T['hermes_64']['ideal']['mean'])}\\%.") if all(d > 2 * e for c in CURVE for d, e in zip(T[c]["gain over as trained"]["seeds"], T[c]["gain over as trained"]["se_each"])) else "NOT PRINTED: at least one fine-tuned network does not gain two standard errors"
    share = {c: {k: [(a - b) / (i - b) for a, b, i in zip(T[c][k]["seeds"], Q[c][k]["seeds"], O["ideal_as_trained"]["seeds"])] for k in ("one copy", "copy per position") if three(T[c][k]) and three(Q[c][k])} for c in CURVE}; O["share_of_the_loss_recovered"] = share
F = {n: {c: q["exact_first_layer"] for c, q in values[n]["curves"].items() if "exact_first_layer" in q} for n in values if any("exact_first_layer" in q for q in values[n]["curves"].values())}
if len(F.get("deployed", {})) == 2:
    f = F["deployed"]; most = [CURVE[c] for c in CURVE if f[c]["share_of_the_loss"] > 0.5]
    slots["n5-first"] = f"For seed 0, an exact first layer gives {one(f['neurram']['mean'])}\\% on NeuRRAM and {one(f['hermes_64']['mean'])}\\% on HERMES-64, which is {100 * f['neurram']['share_of_the_loss']:.0f}\\% and {100 * f['hermes_64']['share_of_the_loss']:.0f}\\% of the loss" + (f", so most of the loss on {' and '.join(most)} still arises in the first layer." if most else ", so the first layer no longer causes most of it.")
a = O["ageing"]
if three(a["B5L"]["rise"]) and three(a["B0"]["one_day"]):
    up = a["B5L"]["rise"]; clear = all(abs(d) > 2 * e for d, e in zip(up["seeds"], up["se_each"])) and len({d > 0 for d in up["seeds"]}) == 1
    slots["n5-ageing"] = (f"Rewriting changes the age of the cells: when NeuRRAM reads each rewritten tile one second after its write and each stationary tile after a day, a plan with one copy of each kernel that rewrites every tile keeps {one(a['B5L']['one_second']['mean'])}\\%, {one(abs(up['mean']))}\\,pp {'more' if up['mean'] > 0 else 'less'} than with day-old cells." if clear else "The age of the cells changes the accuracy by less than two standard errors on at least one seed.")
if "n5-loss" in slots and "n5-passes" in slots:
    rec = O.get("share_of_the_loss_recovered"); most = rec and all(x > 0.5 for c in CURVE for x in rec[c]["one copy"])
    slots["n5-conclusion"] = "On analog cores, the write error costs accuracy. At equal cell age, the number of passes does not add to this loss" + (", and training with the error recovers most of it for one copy of each kernel." if most else ".") if not slots["n5-loss"].startswith("NOT") and not slots["n5-passes"].startswith("CLAIM") else "NOT PRINTED (see n5-loss and n5-passes)"
if len(states) > 1: problems.append(f"rows of {len(states)} code states")
fails = [json.loads(f.read_text()) for f in sorted(R.glob("*.failed.json"))]; unsound = [f.name for f in sorted(R.glob("*.unsound.json"))]
kinds = {k: [r for i, r in rows.items() if i[0] == k] for k in "MSC"}
repeats = dict(readings=len(rows), outputs_computed_again_on_the_cpu=sum(r["repeat_on_cpu"]["outputs"] for r in rows.values()), differing=sum(r["repeat_on_cpu"]["differing"] for r in rows.values()), sums_off_the_grid=sum(sum(r["off_grid_sums"].values()) for r in rows.values()), cards=sorted({str(r["card_index"]) for r in rows.values()}), failed_attempts=[dict(job=f["job"], card=f["card_index"], error=f["error"][:300]) for f in fails], unsound_attempts=unsound)
draws = {"loads of 50 images per mean reading": sorted({r["loads"] for r in kinds["M"]}), "deployments per spread reading": sorted({r["deployments"] for r in kinds["S"]}), "coupled draws per network and setting": sorted({r["deployments"] for r in kinds["C"]}), "readings": {k: len(v) for k, v in kinds.items()}, "loads in all readings": sum(r["loads"] for v in kinds.values() for r in v)}
out = dict(format="n5-slots/1", written=time.strftime("%F %T"), record=spec["record"], split="development, 5,000 images", inputs="signed", converters="exact, except the coupled runs marked 6 bits", states=sorted(states), problems=problems, not_run=[i for s, i in missing if s > 1], slots=slots, over_seeds=O, first_layer=F, control=control, values=values, figure=sorted(figure, key=lambda f: (f["network"], f["curve"], f["written_copies"], f["writing_passes"])), draws=draws, guards=repeats)
DEST.parent.mkdir(parents=True, exist_ok=True); DEST.write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(slots, indent=1)); print("draws", json.dumps(draws)); print("guards", json.dumps(repeats)[:900])
for f in out["figure"]: print(f"{f['network']:18s} {f['curve']:10s} {f['written_copies']:14s} {f['plan']:4s} passes {f['passes']:5d} writing {f['writing_passes']:4d}  {f['mean']:6.2f} +- {f['se'] or 0:.2f}  SD {f['sd_between_deployments'] or 0:.2f}  {f['reading']} loads {f['loads']}")
sh = lambda x: "-" if x is None else f"{x['mean']:.2f} (seeds {' '.join(f'{v:.2f}' for v in x['seeds'])}, se {x['se_of_the_draws']:.2f})"
print("\nideal as trained", sh(O["ideal_as_trained"]))
for c in CURVE:
    for k, q in O["chips"][c].items(): print(*[f"{c:10s} {k:10s} {n:44s} {sh(x)}" for n, x in q.items() if x], sep="\n")
for p, q in O["ageing"].items(): print(*([f"ageing {p:4s} {k:12s} {sh(x)}" for k, x in q.items()] if "seeds" not in (q or {}) and q else [f"ageing {p} {sh(q)}"]), sep="\n")
print("first layer exact", json.dumps(F)); print("control", json.dumps({n: v["curves"] for n, v in control.items()})); print("recovered", json.dumps(O.get("share_of_the_loss_recovered")))
print("not run:", len(out["not_run"])); print("PROBLEMS" if problems else "no problem", *problems[:30], sep="\n  ")
