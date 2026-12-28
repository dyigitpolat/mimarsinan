""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); ROWS = sys.argv[3:]
KS, LIFE_H, RATE = (1, 16, 64), 43_800.0, 30.0
LABEL = {"generic_estimated_22nm": "Generic 22 nm", "hermes_64": "HERMES-64", "neurram": "NeuRRAM", "isaac_like": "ISAAC-like", "sram_cim_macro": "SRAM macro",
         "study_compass": "COMPASS-geometry study", "study_isaac_like": "ISAAC-like study", "study_vr_like": "Multi-bit-cell study", "loihi": "Loihi", "truenorth": "TrueNorth", "odin": "ODIN"}
TRAINED = ("C1", "S1", "ViT"); TABLE = ("sram_cim_macro", "generic_estimated_22nm", "neurram", "hermes_64", "isaac_like")
load = lambda p: json.loads(p.read_text())
pairs = [load(p) for p in sorted((ROOT / "pairs").glob("*.json"))]; files = [load(p) for p in sorted((ROOT / "designs").rglob("*.json"))]
samples = [load(p) for p in sorted((ROOT / "samples").glob("*.json"))]
states = {(r["state"]["commit"], r["state"]["files_sha256"], r["state"]["programs_sha256"]) for r in pairs + files + samples}
errors = [(r["network"], r["chip"], r.get("cores"), r["error"]) for r in pairs + files + samples if r.get("error")]

designs, rejected, late = {}, {}, []
for r in files:
    if r.get("error") or r.get("same_design_as"): continue
    key = (r["network"], r["chip"], r["cores"])
    if r.get("refusal"): rejected.setdefault(key, r); continue
    if r.get("over_limit"): late.append(r); continue
    designs.setdefault(key + (r["plan"]["content"],), r)
rejected = {k: r for k, r in rejected.items() if not any(d[:3] == k for d in designs)}
designs = list(designs.values()); random_, trained = [d for d in designs if d["network"] not in TRAINED], [d for d in designs if d["network"] in TRAINED]
main = lambda d: next(p["store"] for p in d["prices"] if p["host"])
rewrites = lambda d: d["plan"]["writing_passes"] > 0
mid = lambda p, name: (p.get("terms", {}).get(name) or [None] * 3)[1]
def prices(d, host=True, store=None): return [p for p in d["prices"] if p["host"] == host and (store is None or p["store"] == store) and not p.get("refusal")]
def at(d, k, host=True, store=None):
    ""
    p = next((p for p in prices(d, host, store or main(d)) if p["K"] == k), None)
    if host or p is None or p["rate_met"] is not None: return p
    q = at(d, k); t = q and mid(q, "e2e_latency_s")
    if t is None: return p
    t -= (mid(q, "latency_host_s") or 0) + (mid(q, "latency_host_link_s") or 0); return {**p, "rate_met": 1 / t >= RATE, "by_subtraction": True}
settings = lambda chip: len({(p["store"], p["K"]) for d in designs if d["chip"] == chip for p in d["prices"] if p["host"]}) or 6


PARTS = ("compute and passes", "host work", "host link", "weight writes")
def parts(p):
    ""
    t = mid(p, "e2e_latency_s")
    if t is None: return None
    host, link, write = (mid(p, n) or 0.0 for n in ("latency_host_s", "latency_host_link_s", "latency_write_exposed_s"))
    return dict(zip(PARTS, (t - host - link - write, host, link, write)))
def alone(p): return [k for k, v in parts(p).items() if v > 1 / RATE]
def causes(ps):
    ""
    ps = [p for p in ps if p and p["rate_met"] is False and parts(p)]; n = Counter(x for p in ps for x in alone(p)); top = max(n.values(), default=0)
    return {"miss_the_rate": len(ps), "alone_over_the_budget": {k: n[k] for k in PARTS}, "no_part_alone": sum(not alone(p) for p in ps), "main_cause": [k for k in PARTS if top and n[k] == top],
            "largest_part": dict(Counter(max(parts(p), key=parts(p).get) for p in ps))}


def feasible(ds, k, host=True, store=None):
    q = [p for p in (at(d, k, host, store) for d in ds if rewrites(d)) if p]; both = lambda p: bool(p["life_met"] and p["rate_met"])
    every = lambda p: p["verdicts"].get("lifetime_admissible") == "admitted" and p["verdicts"].get("rate_admissible") == "admitted"
    return {"rewriting": len(q), "service_life": sum(p["life_met"] is True for p in q), "rate": sum(p["rate_met"] is True for p in q), "both": sum(map(both, q)),
            "both_at_every_corner": sum(map(every, q)), "no_life_reading": sum(p["life_met"] is None for p in q), "no_time_reading": sum(p["rate_met"] is None for p in q), "time_by_subtraction": sum(bool(p.get("by_subtraction")) for p in q)}
chips = sorted({p["chip"] for p in pairs}, key=lambda c: list(LABEL).index(c))
table = {c: {"label": LABEL[c], "main_store": next((main(d) for d in random_ if d["chip"] == c), None), "networks": len({d["network"] for d in random_ if d["chip"] == c and rewrites(d)}),
             "configurations": sum(d["chip"] == c for d in random_), "smaller_than_the_network": sum(d["chip"] == c and d["x_w"] > 1 for d in random_),
             "by_batch": {k: feasible([d for d in random_ if d["chip"] == c], k) for k in KS}, "without_host": {k: feasible([d for d in random_ if d["chip"] == c], k, False) for k in KS},
             "by_store_at_64": {st: feasible([d for d in random_ if d["chip"] == c], 64, True, st) for st in dict.fromkeys(p["store"] for d in random_ if d["chip"] == c for p in d["prices"] if p["host"])},
             "why_the_rate_is_missed": {k: causes([at(d, k) for d in random_ if d["chip"] == c and rewrites(d)]) for k in KS},
             "smaller_chips_only": {k: feasible([d for d in random_ if d["chip"] == c and d["x_w"] > 1], k) for k in KS}} for c in chips}


panel_a = []
for c in chips:
    est = [d for d in random_ if d["chip"] == c]; n = sum(len(prices(d)) for d in est); per = settings(c)
    s = [x for x in samples if x["chip"] == c]
    panel_a.append({"id": c, "label": LABEL[c], "configurations": len(est), "estimated": n, "over_budget": per * sum(r["chip"] == c for r in late if r["network"] not in TRAINED),
                    "refused": per * sum(k[1] == c and k[0] not in TRAINED for k in rejected) + sum(1 for d in est for p in d["prices"] if p["host"] and p.get("refusal")),
                    "networks_rejected": {p["network"]: p["refusal"]["reason"][:200] for p in pairs if p["chip"] == c and p.get("refusal")},
                    "samples": sum("comparison" in x for x in s), "samples_equal": sum(bool((x.get("comparison") or {}).get("agree")) for x in s),
                    "samples_without_design": sum(bool(x.get("no_design")) for x in s) + sum(p["chip"] == c and bool(p.get("refusal")) for p in pairs), "builder_refusals": sum(bool(x.get("builder_refusal")) for x in s)})


accuracy = {}
if ROWS:
    import accuracy as A
    accuracy = A.inherit(ROWS)
def shown(v): r = float(f"{v:.2g}"); return (f"{int(round(r)):,}" if r >= 10 else f"{r:g}") + "\u00d7"
def factor(lo, hi): return {"value": hi / lo, "display": shown(hi / lo), "of": [lo, hi], "rule": "greatest over least, two significant digits"}
def front(points):
    out, best = [], math.inf
    for t, e in sorted(points):
        if e < best: out.append([t, e]); best = e
    return out
NAMES = {"C1": ("C1.T-INT.b", "ResNet-18 w1"), "S1": ("S1.T-INT.b", "DenseNet-BC k12"), "ViT": ("ViT.T-VAL8-INT.b", "ViT-Lite-7/4, host attention")}
networks = []
for net in TRAINED:
    ds = [d for d in trained if d["network"] == net]; pts = sorted(((mid(p, "e2e_latency_s"), mid(p, "energy_per_inference_mj"), mid(p, "lifetime_hours"), d["x_w"] > 1, p["K"], d["plan"]["passes"], p["store"], d["cores"], d["order"], d["plan"]["writing_passes"])
                                                                     for d in ds for p in prices(d) if mid(p, "e2e_latency_s") is not None and mid(p, "energy_per_inference_mj") is not None), key=lambda x: x[:2])
    if not pts: continue
    cols = dict(zip(("time_s", "energy_mj", "lifetime_h", "smaller_chip", "batch", "passes", "store", "cores", "order", "writing_passes"), map(list, zip(*pts)))); lives = [v for v in cols["lifetime_h"] if v is not None]
    got = (accuracy.get(net) or {}).get("accuracy"); t, e = cols["time_s"], cols["energy_mj"]; orders = lambda v: round(math.log10(max(v) / min(v)), 2)

    networks.append({"id": NAMES[net][0], "key": net, "label": NAMES[net][1], "chip": ds[0]["chip"], "chip_label": LABEL[ds[0]["chip"]],
                     "accuracy": got and {"count": got["correct"], "images": got["images"], "pct": round(100 * got["correct"] / got["images"], 2), "rule": "equal network, weights, chip description and computation parameters", "rows": [r["row"] for r in accuracy[net]["rows"]]},
                     "configurations": len(pts), "plans": len(ds), **cols, "front": front(zip(t, e)),
                     "span": {"time_orders": orders(t), "energy_orders": orders(e), "time_factor": factor(min(t), max(t)), "energy_factor": factor(min(e), max(e)), "time_s": [min(t), max(t)], "energy_mj": [min(e), max(e)],
                              "floor_margin_factor": factor(LIFE_H, min(lives)) if lives else None, "lifetime_h": [min(lives), max(lives)] if lives else None, "lifetime_configurations": len(lives), "no_cell_written": len(pts) - len(lives)},
                     "checked": [], "checked_summary": "filled by V5: every plan of v5_plans, built and checked"})


def bounds(d, host=True):
    p = at(d, 64, host)
    return {"network": d["network"], "cores": d["cores"], "order": d["order"], "x_w": d["x_w"], "passes": d["plan"]["passes"], "writing_passes": d["plan"]["writing_passes"],
            "least_batch_life": p and p["least_batch_life"], "least_batch_rate": p and p.get("least_batch_rate"), "least_batch_write_time_alone": p and mid(p, "latency_write_exposed_s") is not None and RATE * 64 * mid(p, "latency_write_exposed_s"),
            "time_at_64_s": p and mid(p, "e2e_latency_s"), "parts_at_64_s": p and parts(p), "time_without_writes_s": p and parts(p) and sum(v for k, v in parts(p).items() if k != "weight writes"), "life_at_64_h": p and mid(p, "lifetime_hours")}
panel_d = {c: [bounds(d) for d in random_ if d["chip"] == c and rewrites(d)] for c in ("neurram", "hermes_64", "isaac_like")}
def stricter(rows):
    out = Counter()
    for r in rows:
        e, b = r["least_batch_life"], r["least_batch_rate"]
        out["no reading" if e is None or b is None else "no batch meets the rate" if b == "none" else "rate" if b > e else "service life"] += 1
    return dict(out)
ana1 = {f"{n} on {c}, {'with' if h else 'without'} host": sorted((bounds(d, h) for d in random_ if (d["network"], d["chip"]) == (n, c)), key=lambda r: -r["x_w"]) for n, c in (("tv_resnet50", "neurram"), ("tv_resnet18", "hermes_64")) for h in (True, False)}

def no_batch(rows):
    ""
    held = [r for r in rows if r["writing_passes"] and r["least_batch_rate"] == "none"]; span = lambda v: [min(v), max(v)] if v else None
    return {"rewriting": sum(bool(r["writing_passes"]) for r in rows), "no_batch_meets_the_rate": len(held), "budget_s": 1 / RATE, "time_without_writes_s": span([r["time_without_writes_s"] for r in held]),
            "compute_and_passes_s": span([r["parts_at_64_s"]["compute and passes"] for r in held]), "host_link_s": span([r["parts_at_64_s"]["host link"] for r in held]),
            "compute_and_link_alone_over_the_budget": sum(r["parts_at_64_s"]["compute and passes"] + r["parts_at_64_s"]["host link"] > 1 / RATE for r in held), "batch_for_the_write_time_alone": span([math.ceil(r["least_batch_write_time_alone"]) for r in held])}
misses = [{"network": d["network"], "chip": d["chip"], "cores": d["cores"], "order": d["order"], "x_w": round(d["x_w"], 4), "rewrites": rewrites(d), "store": p["store"], "batch": p["K"], "time_s": mid(p, "e2e_latency_s"), "parts_s": parts(p), "alone_over_the_budget": alone(p)}
          for d in designs for p in prices(d) if p["rate_met"] is False and parts(p)]


groups = defaultdict(list)
for d in trained: groups[(d["network"], d["order"], d["plan"]["digest"])].append(d)
v5 = [{"network": n, "order": o, "plan": h, "cores": sorted(d["cores"] for d in g), "x_w": sorted(round(d["x_w"], 3) for d in g), "passes": g[0]["plan"]["passes"], "writing_passes": g[0]["plan"]["writing_passes"]} for (n, o, h), g in sorted(groups.items())]
designs_v5 = [{"network": d["network"], "cores": d["cores"], "budgets": d["budgets"], "order": d["order"], "x_w": round(d["x_w"], 3), "plan": d["plan"]["digest"], "passes": d["plan"]["passes"], "writing_passes": d["plan"]["writing_passes"]} for d in trained]
count = lambda ds: sum(len(prices(d)) for d in ds)
text = {"networks": len({p["network"] for p in pairs} - set(TRAINED)), "chips": len(chips), "pairs": sum(p["network"] not in TRAINED for p in pairs), "pairs_rejected": sum(bool(p.get("refusal")) for p in pairs),
        "configurations": len(random_), "candidates_estimated": count(random_), "candidates_refused": sum(r["refused"] for r in panel_a), "candidates_over_limit": sum(r["over_budget"] for r in panel_a),
        "configurations_smaller_than_the_network": sum(d["x_w"] > 1 for d in random_), "candidates_that_inherit": sum(n["configurations"] for n in networks if n["accuracy"]), "candidates_of_trained_networks": count(trained), "plans_behind_them": len(designs_v5), "distinct_programs_behind_them": len(v5),
        "samples_built": sum(r["samples"] for r in panel_a), "samples_equal": sum(r["samples_equal"] for r in panel_a), "samples_without_design": sum(r["samples_without_design"] for r in panel_a),
        "chips_with_configurations_below_the_life_at_64": [c for c in chips if any(p["life_met"] is False for p in (at(d, 64) for d in random_ if d["chip"] == c and rewrites(d)) if p)],
        "resnet50_on_neurram": no_batch(ana1["tv_resnet50 on neurram, with host"]), "candidates_that_miss_the_rate": len(misses),
        "pairs_rejected_by": Counter((LABEL[p["chip"]] + ": " + p["refusal"]["name"]) for p in pairs if p.get("refusal")).most_common(),
        "rejected_reasons": Counter((r["refusal"]["name"] + ": " + r["refusal"]["reason"].split("(")[0])[:120] for r in rejected.values()).most_common(12)}
out = {"format": "exp1-collected/1", "states": sorted(states), "errors": errors, "text": text, "table_feasible": table, "chips": [{**r, "total": r["estimated"] + r["over_budget"] + r["refused"]} for r in panel_a], "chips_total": {"points": sum(r["estimated"] + r["over_budget"] + r["refused"] for r in panel_a)},
       "samples_total": {"equal": text["samples_equal"], "sampled": text["pairs"], "refused_before_build": text["samples_without_design"]}, "networks": networks, "floor": {"hours": LIFE_H, "years": 5}, "rate_per_s": RATE,
       "batch_bounds": {"configurations": panel_d, "stricter": {c: stricter(v) for c, v in panel_d.items()}}, "section_vi_d": ana1, "rate_misses": misses, "v5_plans": v5, "v5_configurations": designs_v5,
       "samples": [{k: x.get(k) for k in ("network", "chip", "design", "budgets", "x_w", "comparison", "builder_refusal", "no_design", "wall_s")} for x in samples]}
OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(out, indent=1, default=str))
if any(p["refusal"]["name"] == "NoSharedKernel" for p in pairs if p.get("refusal")): print("WARNING: a pair is rejected by the driver, not by the toolchain")
if len(states) > 1: print("WARNING: results of", len(states), "code states")
print(json.dumps(text, indent=1, default=str)); print("errors", len(errors), errors[:3])
print(f"{'Table V, batch 64':24s}" + "".join(f"{x:>14s}" for x in ("rewriting", "service life", "rate", "both")))
for c in TABLE:
    if c in table: t = table[c]["by_batch"][64]; print(f"{LABEL[c]:24s}" + "".join(f"{t[x]:14d}" for x in ("rewriting", "service_life", "rate", "both")) + "   rate missed by " + " and ".join(table[c]["why_the_rate_is_missed"][64]["main_cause"] or ["no part alone"]))
