""
import json, sys
from itertools import combinations
from collections import Counter
from pathlib import Path
CL = Path("records/revision/fpga_demonstration/closed_loop"); CEN = Path("/scratch/fpga_runs/closed_loop/census"); sys.path.insert(0, str(CL / "scripts")); import model as M
cards = [c for c in json.loads((CL / "comparison.json").read_text())["cards"] if c.get("pred_device_ms") and c.get("measured_device_ms")]; census = {}; F = 100e6
def doc(n):
    if n not in census: census[n] = json.loads((CEN / f"{n}.json").read_text())
    return census[n]
def linear(kind):
    def f(fam, neurons, c, cap, *, arm="resident", program_words=0):
        sweep = 512 if fam == "stock" else neurons; e = c["aer_spikes"] + c["aer_trefs"]
        load = 0 if arm != "as_run" else (36864 * 160 if fam == "stock" else program_words)
        return (c["words"] / 3 * sweep + c["wait_cycles"] + load) if kind == "words" else (e * sweep + load) if kind == "events" else (e * sweep + c["wait_cycles"] + load)
    return f
GEO = {"stock_nc8_usp": ("stock", 256, 256), "stock_nc16_usp": ("stock", 256, 256), "wide_ce_nc4": ("gen", 1024, 256), "small_ce_nc16": ("gen", 1024, 64), "small_ce_nc64": ("gen", 1024, 64), "large_ce_nc2": ("gen", 1024, 512), "loop_n16_u8": ("gen", 512, 16), "loop_n16_u16": ("gen", 512, 16)}
own = M.pass_cycles; rows = []
for c in cards:
    fam, ax, n = GEO[c["design_name"]]; d = doc(c["network"]); S = sorted({r["sample"] for r in d["pass_rows"]})[:c["measured_samples"]]; design = dict(family=fam, axons=ax, neurons=n, units=c["K"], cores_per_unit=1); r = dict(label=c["label"], design=c["design_name"], network=c["network"], K=c["K"], arm=c["arm"], measured_ms=c["measured_device_ms"], formula_ms=c["pred_device_ms"])
    for name, fn in (("formula_again", own), ("words", linear("words")), ("events", linear("events")), ("events_and_waits", linear("events_and_waits"))):
        M.pass_cycles = fn; r[name + "_ms"] = M.deployment(d, design, arm=c["arm"], samples=set(S), campaign_samples=len(S))["device_time_per_inference_s"] * 1e3
    M.pass_cycles = own; rows.append(r)
bad = [r["label"] for r in rows if abs(r["formula_again_ms"] / r["formula_ms"] - 1) > 1e-3]; print(len(rows), "campaigns, formula reproduced except", bad)
def rank(key, sel=rows):
    ok = tie = wrong = 0; worst = None; inv = []
    for a, b in combinations(sel, 2):
        if a["measured_ms"] == b["measured_ms"] or a["formula_ms"] == b["formula_ms"]: continue
        m, p = a["measured_ms"] / b["measured_ms"], a[key] / b[key]
        if abs(p - 1) < 1e-12: tie += 1; continue
        if (m > 1) == (p > 1): ok += 1
        else:
            wrong += 1; size = max(m, 1 / m); inv.append(size)
            if worst is None or size > worst["measured_ratio"]: s, l = (a, b) if a["measured_ms"] < b["measured_ms"] else (b, a); worst = dict(measured_ratio=size, estimated_ratio=l[key] / s[key], faster=s["label"], slower=l["label"], faster_ms=[s["measured_ms"], s[key]], slower_ms=[l["measured_ms"], l[key]])
    n = ok + tie + wrong; inv.sort(); return dict(pairs=n, correct=ok, tied=tie, reversed=wrong, share_correct=ok / n, largest_inversion=worst, median_inversion=inv[len(inv) // 2] if inv else None, reversed_beyond_10_percent=sum(x > 1.1 for x in inv))
out = dict(campaigns=len(rows), rows=rows, ranking={}); err = lambda k, s: [min(v := [r[k] / r["measured_ms"] for r in s]), max(v)]
for key, what in (("formula_ms", "cycle formula"), ("words_ms", "linear timing model of Fig. 8(c)"), ("events_ms", "estimate (3), events and loads"), ("events_and_waits_ms", "estimate (3) plus the declared waiting cycles")):
    d = out["ranking"][what] = dict(all=rank(key), estimate_over_measurement=err(key, rows))
    d["distinct designs, networks, units and arms"] = rank(key, list({(r["design"], r["network"], r["K"], r["arm"]): r for r in rows}.values()))
    d["generated cores only"] = rank(key, [r for r in rows if not r["design"].startswith("stock")]); d["runs that keep the configuration"] = rank(key, [r for r in rows if r["arm"] == "resident"]); d["runs that load it"] = rank(key, [r for r in rows if r["arm"] == "as_run"])
    print("==", what, "over measurement", [round(x, 3) for x in d["estimate_over_measurement"]]); [print("  ", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}) for k, v in d.items() if isinstance(v, dict)]
json.dump(out, open(sys.argv[1], "w"), indent=1)
