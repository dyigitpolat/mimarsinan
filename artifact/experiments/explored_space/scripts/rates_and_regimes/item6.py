""
import json, sys, math
from collections import defaultdict, Counter
from pathlib import Path
X = Path("records/revision/exploration"); TR = ("C1", "S1", "ViT"); NAME = {"C1": "ResNet-18", "S1": "DenseNet-BC", "ViT": "ViT-Lite-7/4"}
seen, D = set(), []
for f in sorted((X / "out/results/designs").rglob("*.json")):
    r = json.loads(f.read_text())
    if r.get("error") or r.get("same_design_as") or r.get("refusal") or r.get("over_limit"): continue
    k = (r["network"], r["chip"], r["cores"], r["plan"]["content"])
    if k not in seen: seen.add(k); D.append(r)
rnd, trained = [d for d in D if d["network"] not in TR], [d for d in D if d["network"] in TR]; main = lambda d: next(p["store"] for p in d["prices"] if p["host"]); mid = lambda p, n: (p["terms"].get(n) or [None] * 3)[1]
at = lambda d, K, st=None: next((p for p in d["prices"] if p["host"] and p["K"] == K and p["store"] == (st or main(d)) and not p.get("refusal")), None); RW = lambda d: d["plan"]["writing_passes"] > 0
out = {}

a = {}
for n in TR:
    c = [(d, p) for d in trained if d["network"] == n for p in d["prices"] if p["host"] and not p.get("refusal")]; t = [1e3 * mid(p, "e2e_latency_s") for d, p in c]
    hit = [(d, p) for d, p in c if p["rate_met"]]; rw = [(d, p) for d, p in c if RW(d)]
    a[NAME[n]] = dict(candidates=len(c), reach_the_rate=len(hit), by_batch={K: sum(p["K"] == K for d, p in hit) for K in (1, 16, 64)}, candidates_by_batch={K: sum(p["K"] == K for d, p in c) for K in (1, 16, 64)}, by_store=dict(Counter(p["store"] for d, p in hit)),
        rewriting=len(rw), rewriting_that_reach_the_rate=sum(p["rate_met"] for d, p in rw), smaller_than_the_network=sum(d["x_w"] > 1 for d, p in c), smaller_that_reach_the_rate=sum(d["x_w"] > 1 and p["rate_met"] for d, p in c),
        reach_rate_and_life=sum(bool(p["rate_met"] and p["life_met"]) for d, p in c), time_ms=[min(t), max(t)], time_ms_without_writes=[min(v := [1e3 * (mid(p, "e2e_latency_s") - mid(p, "latency_write_exposed_s")) for d, p in c]), max(v)],
        largest_part=dict(Counter(max({"writes": mid(p, "latency_write_exposed_s"), "host work": mid(p, "latency_host_s") or 0, "host link": mid(p, "latency_host_link_s") or 0, "compute and passes": mid(p, "e2e_latency_s") - mid(p, "latency_write_exposed_s") - (mid(p, "latency_host_s") or 0) - (mid(p, "latency_host_link_s") or 0)}.items(), key=lambda x: x[1])[0] for d, p in c if not p["rate_met"])))
out["rate_of_the_252"] = dict(networks=a, candidates=sum(v["candidates"] for v in a.values()), reach_the_rate=sum(v["reach_the_rate"] for v in a.values()), note="with inherited accuracy: ResNet-18 and ViT-Lite-7/4 (174); DenseNet-BC waits for its row W05")

g = defaultdict(list)
for d in trained: g[(d["network"], d["order"], d["plan"]["digest"])].append(d)
out["grouping"] = dict(stores=sorted({p["store"] for d in trained for p in d["prices"]}), batches=[1, 16, 64], configurations=len(trained), plans=len(g), per_network={NAME[n]: dict(plans=sum(k[0] == n for k in g), configurations=sum(d["network"] == n for d in trained), candidates=6 * sum(d["network"] == n for d in trained)) for n in TR},
    plans_table=[dict(network=NAME[n], order={"shared": "consecutive layers share passes", "turn": "one layer after another"}[o], plan=h, core_counts=sorted(d["cores"] for d in v), passes=v[0]["plan"]["passes"], writing_passes=v[0]["plan"]["writing_passes"], candidates=6 * len(v)) for (n, o, h), v in sorted(g.items(), key=lambda x: (TR.index(x[0][0]), x[0][1], -len(x[1])))])
out["core_cells_generic"] = trained[0]["core_cells"]

def rest(p, drop=("latency_write_exposed_s",)): return mid(p, "e2e_latency_s") - sum(mid(p, n) or 0 for n in drop)
c = {}
for chip in ("sram_cim_macro", "generic_estimated_22nm", "neurram", "hermes_64", "isaac_like"):
    q = [(d, at(d, 64)) for d in rnd if d["chip"] == chip and RW(d)]; q = [(d, p) for d, p in q if p]; miss = [(d, p) for d, p in q if not p["rate_met"]]; none = [(d, p) for d, p in q if p["least_batch_rate"] == "none"]
    assert all((rest(p) >= 1 / 30) == (p["least_batch_rate"] == "none") for d, p in q), chip
    chiponly = [p for d, p in none if rest(p, ("latency_write_exposed_s", "latency_host_s", "latency_host_link_s")) >= 1 / 30]
    link = sum((mid(p, "latency_host_link_s") or 0) >= 1 / 30 for d, p in none); low = sum(bool((p["terms"]["e2e_latency_s"][0] - p["terms"]["latency_write_exposed_s"][0]) >= 1 / 30) for d, p in q)
    c[chip] = dict(rewriting=len(q), miss_at_batch_64=len(miss), no_batch_reaches_the_rate=len(none), a_larger_batch_would=len(miss) - sum(p["least_batch_rate"] == "none" for d, p in miss), chip_time_alone_exceeds=len(chiponly), host_link_alone_exceeds=link, no_batch_also_at_the_low_times=low,
        by_network=dict(Counter(d["network"] for d, p in none)), least_batch_of_the_others=(lambda v: [min(v), max(v)] if v else None)([p["least_batch_rate"] for d, p in q if p["least_batch_rate"] != "none"]))
out["rate_without_weight_writes"] = c

PR = Path("/work/worktrees/frozen-rc3/src/mimarsinan/deployment_record/platform_physics/profiles"); E = {}
for chip in c: x = json.loads((PR / f"{chip}.json").read_text())["constants"]["endurance_cycles"]; E[chip] = [x.get("low", x["nominal"]), x["nominal"], x.get("high", x["nominal"])]
tab = {}
for chip in c:
    q = [at(d, 64) for d in rnd if d["chip"] == chip and RW(d)]; q = [p for p in q if p]; nom = E[chip][1]
    def row(e, ps=q): life = [p["least_batch_life"] * nom / e <= 64 * (1 + 1e-12) for p in ps]; return dict(rewriting=len(ps), service_life=sum(life), rate=sum(p["rate_met"] for p in ps), both=sum(l and p["rate_met"] for l, p in zip(life, ps)))
    assert row(nom)["service_life"] == sum(p["life_met"] for p in q), (chip, row(nom))
    need = sorted(p["least_batch_life"] * nom / 64 for p in q)
    needb = sorted(p["least_batch_life"] * nom / 64 for p in q if p["rate_met"])
    cases = Counter(p["verdicts"]["lifetime_admissible"] for p in q); tab[chip] = dict(endurance=E[chip], low=row(E[chip][0]), nominal=row(nom), high=row(E[chip][2]), decades={f"1e{x}": row(10.0 ** x) for x in range(4, 17)} if chip not in ("sram_cim_macro", "generic_estimated_22nm") else None,
        least_endurance_with_one_configuration=need[0] if need else None, endurance_for_all=need[-1] if need else None, least_endurance_with_one_that_meets_both=needb[0] if needb else None, verdict_over_every_cost_case=dict(cases), both_in_every_cost_case=sum(p["verdicts"]["lifetime_admissible"] == "admitted" and p["verdicts"]["rate_admissible"] == "admitted" for p in q))
out["table_v_over_endurance"] = tab

def least(net, chip, orders=("shared", "turn"), cores=None):
    r = []
    for d in rnd:
        if d["network"] == net and d["chip"] == chip and RW(d) and d["order"] in orders and (cores is None or d["cores"] == cores):
            p = at(d, 64); r.append(dict(cores=d["cores"], order=d["order"], x_w=d["x_w"], K_E_nominal=p["least_batch_life"], K_r=p["least_batch_rate"], time_without_writes_s=rest(p), K_r_write_time_alone=30 * 64 * mid(p, "latency_write_exposed_s"), endurance_nominal=E[chip][1]))
    return sorted(r, key=lambda r: (r["order"], -r["cores"]))
h = least("tv_resnet18", "hermes_64"); n50 = least("tv_resnet50", "neurram"); out["resnet18_on_hermes_64"] = h; out["resnet50_on_neurram_4_bit"] = n50
def span(rs, e): v = [r["K_E_nominal"] * r["endurance_nominal"] / e for r in rs]; return [min(v), max(v)]
out["hermes_spans"] = {o: {f"{e:.0e}": span([r for r in h if r["order"] == o], e) for e in (1e8, 1e9, 1e10, 1e11, 1e12)} | dict(rate=[min(r["K_r"] for r in h if r["order"] == o), max(r["K_r"] for r in h if r["order"] == o)], endurance_at_which_both_are_equal=[min(v := [r["K_E_nominal"] * 1e10 / r["K_r"] for r in h if r["order"] == o]), max(v)]) for o in ("shared", "turn")}

A = {}
for f in sorted((X.parent / "priced_results/out_rc3/ana1").glob("*.json")):
    r = json.loads(f.read_text()); rd = {(x["host"], x["K"]): x for x in r["readings"]}
    p = rd[(True, 64)]; m = p["min_batch"]; A[f.stem] = dict(network=r.get("network"), cores=r["cores"], x_w=r["x_w"], K_E_least_census=m["k_endurance_census"], K_E_closed_form=m["k_endurance_closed_fluid"], K_r=p.get("least_batch_rate"), write_time_alone=p.get("write_time_alone"), time_without_writes_s=p.get("time_without_writes_s"))
out["ana1"] = A
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(json.dumps(out["rate_of_the_252"], indent=0)); print(json.dumps(out["grouping"]["per_network"])); [print(r) for r in out["grouping"]["plans_table"]]; print(json.dumps(c, indent=0));
for k, v in tab.items(): print(k, {a: b for a, b in v.items() if a != "decades"}); print("    ", {a: (b["service_life"], b["both"]) for a, b in (v["decades"] or {}).items()})
print(json.dumps(out["hermes_spans"], indent=0)); [print(r) for r in h + n50]; [print(k, v) for k, v in A.items()]
