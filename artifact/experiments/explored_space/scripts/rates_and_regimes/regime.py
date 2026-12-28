""
import json, sys, glob, statistics
from collections import Counter
from pathlib import Path
LO, HI = 0.099, 62.9; CL5 = "records/11_wave2/explore/cl5/out_644b4c3bc5d7/regime_map.json"
def reading(t):
    c = ["compute-dominated" if v <= LO else "write-dominated" if v >= HI else "mixed" for v in t]; return c[1], c[0] if len(set(c)) == 1 else "changes with the cost case"
out = dict(thresholds=[LO, HI], record=False)

pts, nowrite, noprice = [], 0, Counter(); R = Path(sys.argv[1]); state = set()
for f in sorted(R.glob("designs/*/*/*.json")):
    d = json.loads(f.read_text()); state.add((d.get("state") or {}).get("commit"))
    if d.get("error") or d.get("refusal") or d.get("same_design_as") or "plan" not in d: continue
    tiles = d["plan"]["cores_loaded"]; x = tiles / d["cores"]
    if x <= 1: continue
    for p in d["prices"]:
        if not p["host"] or p.get("refusal"): continue
        w = p.get("write_to_compute") or {}; q = dict(network=d["network"], chip=d["chip"], cores=d["cores"], order=d["order"], store=p["store"], K=p["K"], tiles_per_core=x, writes=d["plan"]["writing_passes"] > 0)
        for a in ("time", "energy"):
            q[a] = w.get(a)
            if w.get(a) and w[a][1] is not None: q[a + "_class"], q[a + "_reading"] = reading(w[a])
            else: noprice[a] += 1
        nowrite += not q["writes"]; pts.append(q)
seen = {}
out["exp1"] = dict(folder=str(R), commits=sorted(c for c in state if c), candidates=len(pts), without_a_write=nowrite, no_reading=dict(noprice), chips=sorted({p["chip"] for p in pts}), networks=sorted({p["network"] for p in pts}),
    by_axis={a: dict(points=sum(bool(p.get(a)) for p in pts), readings=dict(Counter(p[a + "_reading"] for p in pts if p.get(a + "_reading"))), at_nominal=dict(Counter(p[a + "_class"] for p in pts if p.get(a + "_class"))), range=(lambda v: [min(v), max(v)] if v else None)([p[a][1] for p in pts if p.get(a)]), same_in_every_case=sum(p[a + "_reading"] != "changes with the cost case" for p in pts if p.get(a + "_reading"))) for a in ("time", "energy")}, points=pts)

o = [p for p in json.load(open(CL5))["points"] if not p.get("refusal") and (p.get("x_packed") or 0) > 1]; ch = Counter(); moved = []; ratios = []; hold = set(); every = {a: {"before": Counter(), "after": Counter()} for a in ("time", "energy")}
for p in o:
    w, r_ = p.get("programmed_bytes_once"), p.get("reprogrammed_bytes_per_period"); f = w / r_ if w and r_ and p.get("census_passes") is not None and p.get("reprogram_passes") is not None and p["reprogram_passes"] < p["census_passes"] else 1.0
    for a in ("time", "energy"):
        v = (p.get(a) or {}).get("pi_over_k")
        if v and v[1] is not None: every[a]["before"][reading(v)[1]] += 1; every[a]["after"][reading([x / f for x in v])[1]] += 1
for p in o:
    reuse = p.get("census_passes") is not None and p.get("reprogram_passes") is not None and p["reprogram_passes"] < p["census_passes"]
    if not reuse or not p.get("reprogrammed_bytes_per_period"): continue
    over = p["programmed_bytes_once"] / p["reprogrammed_bytes_per_period"]; k = (p["network"], p["target"], p["cores"], p["arm"]); hold.add(k); ratios.append(over)
    for a in ("time", "energy"):
        v = (p.get(a) or {}).get("pi_over_k")
        if not v or v[1] is None: continue
        ch[a + " points with such passes"] += 1; r0, r1 = reading(v), reading([x / over for x in v]); ch[a + " points over-counted by more than 5%"] += over > 1.05
        if r0 != r1: ch[a + " points that change their regime"] += 1; moved.append(dict(network=p["network"], chip=p["target"], cores=p["cores"], K=p["inference_batch_K"], axis=a, before=[v[1], *r0], after=[v[1] / over, *r1]))
out["old_exploration"] = dict(points_beyond_capacity=len(o), plans_with_such_passes=len(hold), over_count=dict(median=statistics.median(ratios), most=max(ratios)) if ratios else None, counts=dict(ch), readings={a: {k: dict(c) for k, c in x.items()} for a, x in every.items()}, points_that_change=moved[:200],
    note="a write that costs the same per byte; the correction divides Pi by programmed bytes over written bytes")
RA = "records/tiers/family_locks/w22/record_644b4c3bc5d7/w22_forms.json"; P_ = json.load(open(CL5))["points"]; RB = json.load(open(RA))["s7"]["robustness"][0]["points"]
q = [P_[r["index"]] for r in RB]; q = [x for x in q if x.get("census_passes") is not None and x.get("reprogram_passes") is not None and x["reprogram_passes"] < x["census_passes"] and x.get("reprogrammed_bytes_per_period")]
out["robregime"] = dict(printed="3,007 of 4,221", points=len(RB), points_with_such_passes=len(q), over_counted_by_more_than_5_percent=sum(x["programmed_bytes_once"] / x["reprogrammed_bytes_per_period"] > 1.05 for x in q), note="the count rests on the old exploration and on the old first load")
Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out["exp1"].items() if k != "points"})); print({k: v for k, v in out["old_exploration"].items() if k != "points_that_change"}, len(moved))
