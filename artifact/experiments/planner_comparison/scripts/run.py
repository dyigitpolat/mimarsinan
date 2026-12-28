""
import statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from lib import *


def plan(net, chip, B, out, fine=True):
    from mimarsinan.search.problems.partition import PLANNERS
    from mimarsinan.search.problems.partition.genetic import GeneticSearch
    from mimarsinan.search.problems.partition.plan import priced
    t0 = time.time(); b = Bench(net, CHIPS[chip]); p = b.problem(B); times = p.times
    res = dict(job=f"plan:{net}:{chip}:{B}", net=net, chip=chip, arrays=CHIPS[chip], B=B, setup_s=round(time.time() - t0, 1), times_ns=dict(vars(times)), soft_cores=len(b.census.softcores),
               units=[(u.segment, len(u.levels), u.wave is not None) for u in p.spans.units], planners={}, code=code_state())
    for n in ("layerwise", "greedy", "exact", "stationary"):
        t = time.time(); res["planners"][n] = plan_record(PLANNERS[n](p), B, time.time() - t)
    t = time.time(); runs = []
    for s in range(SEEDS):
        runs.append((lambda q: (q.time_ns_per_run, s, q))(p.plan_of(GeneticSearch(p.spans, p.cuts(), seed=s).run())))
    runs.sort(key=lambda r: r[:2]); mid = runs[(SEEDS - 1) // 2]
    res["planners"]["genetic"] = {**plan_record(mid[2], B, time.time() - t), "seed": mid[1]}
    res["genetic_seeds_us"] = [r[0] / B / 1e3 for r in sorted(runs, key=lambda r: r[1])]
    if fine:
        from fine import FineProblem
        t = time.time(); whole = FineProblem(p, 1 << 20)
        check = priced(whole.spans, whole.exact.solve([0, -1])[1]).time_ns_per_run / B / 1e3
        f = FineProblem(p); fx = priced(f.spans, f.exact.solve([0, -1])[1]); tx = time.time() - t; t = time.time()
        seeds = [f.plan_of(GeneticSearch(f.spans, f.cuts(), seed=s).run()).time_ns_per_run / B / 1e3 for s in range(SEEDS)]
        res["slices"] = dict(whole_layer_check_us=check, exact_us=fx.time_ns_per_run / B / 1e3, exact_passes=fx.passes, exact_written=fx.written_bytes, genetic_seeds_us=seeds, genetic_median_us=statistics.median_low(seeds),
                             genetic_best_us=min(seeds), slices=[len(u.levels) for u in f.spans.units if u.wave is not None], exact_s=round(tx, 1), genetic_s=round(time.time() - t, 1))
    res.update(wall_s=round(time.time() - t0, 1), peak_gb=rss()); write_json(out, res)
    print(net, chip, B, {n: (round(v["us"], 2), v["passes"], v["wall_s"]) for n, v in res["planners"].items()}, res.get("slices"), res["wall_s"], res["peak_gb"], flush=True)


READINGS = {"host": dict(host=True, devices=1), "chip": dict(host=False, devices=1), "host, 8 DRAM devices": dict(host=True, devices=8),
            "chip, DRAM time and idle power off": dict(host=False, devices=None), "host, DRAM time and idle power off": dict(host=True, devices=None)}


def readings(b, sch, declare, B):
    return {k: b.price(sch, declare, B, **v) for k, v in READINGS.items()}


def price(net, chip, B, planner, plans, out):
    t0 = time.time(); P = json.loads(Path(plans).read_text()); q = P["planners"][planner]; first = same_as(P, planner)
    if first != planner: write_json(out, dict(job=f"price:{net}:{chip}:{B}:{planner}", same_as=first, code=code_state())); print("the same program as", first, flush=True); return
    b = Bench(net, CHIPS[chip]); d = b.declare(B, q["declaration"])
    sch, refusal, ws = b.schedule(d); r = dict(job=f"price:{net}:{chip}:{B}:{planner}", net=net, chip=chip, arrays=CHIPS[chip], B=B, planner=planner, schedule_s=round(ws, 1), plan={k: v for k, v in q.items() if k != "groups"}, code=code_state())
    if refusal is not None: r["refusal"] = refusal
    else:
        r["readings"] = readings(b, sch, d, B); h, c = r["readings"]["host"], r["readings"]["chip"]
        r["check"] = dict(passes=h["passes"] * (1 if h["passes"] == q["passes"] else B) == q["passes"], written=abs(h["write_bytes"] * B - q["written_bytes"]) < 1e-3 * B, offset_us=c["us"] - q["us"], host_us=h["us"] - c["us"])
    r.update(wall_s=round(time.time() - t0, 1), peak_gb=rss()); write_json(out, r)
    print(r["job"], r.get("refusal") or (h["per_s"], c["per_s"], r["check"]), r["wall_s"], r["peak_gb"], flush=True)


def step(net, chip, B, name, out):
    ""
    t0 = time.time(); b = Bench(net, CHIPS[chip]); copies = dict(layer_replication=True, wavefront_group_cores=CHIPS[chip])
    keys = {"base": {}, "copies": copies, "pipeline": copies}[name]; d = b.declare(B, keys, slots=name == "pipeline"); sch, refusal, ws = b.schedule(d)
    r = dict(job=f"step:{net}:{chip}:{B}:{name}", net=net, chip=chip, arrays=CHIPS[chip], B=B, step=name, declare=d, schedule_s=round(ws, 1), code=code_state())
    if refusal is not None: r["refusal"] = refusal
    else: r["readings"] = readings(b, sch, d, B)
    r.update(wall_s=round(time.time() - t0, 1), peak_gb=rss()); write_json(out, r); print(r["job"], r.get("refusal") or {k: v["per_s"] for k, v in r["readings"].items()}, r["wall_s"], r["peak_gb"], flush=True)


if __name__ == "__main__":
    k, a = sys.argv[1], sys.argv[2:]
    if k == "plan": plan(a[0], a[1], int(a[2]), a[3], fine=a[0] == "r18")
    elif k == "price": price(a[0], a[1], int(a[2]), a[3], a[4], a[5])
    elif k == "step": step(a[0], a[1], int(a[2]), a[3], a[4])
    else: raise SystemExit(f"unknown job {k}")
