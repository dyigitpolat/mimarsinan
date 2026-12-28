""
import gzip, sys, traceback
from lib import *
from mimarsinan.deployment_record.cost.absolute.walls.rate import least_batch

OUT = Path(os.environ.get("EXP1_OUT", HERE / "out" / "results")); LIMIT = float(os.environ.get("EXP1_PLAN_LIMIT_S", 3600))

ONE_COPY = 1.0 + 1e-9


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def pair_path(network, chip):
    return OUT / "pairs" / f"{network}__{chip}.json"


def done(path, state):
    ""
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    same = all((r.get("state") or {}).get(k) == state[k] for k in ("files_sha256", "programs_sha256"))
    return r if same and not r.get("error") else None


def attempt_pair(network, chip, departure):
    t0 = time.time(); case = Case(network, chip, departure); net = case.network; t1 = time.time()
    top = 4096 if chip == "truenorth" else UNBOUNDED
    census = case.census(top); t2 = time.time(); core = case.spec["cores"][0]
    r = {"departure": departure, "conversion": net.conversion, "host_census": dict(net.host_census), "weight_cells": census.logical_cells,
         "soft_cores": len(census.softcores), "segments": census.segments, "core": [core["max_axons"], core["max_neurons"]],
         "core_cells": int(core["max_axons"]) * int(core["max_neurons"]), "chip_cores": int(core.get("count", 1)),
         "copies": stored_copies(net, census)}
    if r["copies"]["most_copies"] > ONE_COPY:
        raise RuntimeError(f"the plan stores a kernel {r['copies']['most_copies']:.0f} times although one copy is declared")
    plan = case.plan(census, top, "shared"); r.update(plan=loaded(plan), M1=loaded(plan)["cores_loaded"])
    r["cores"] = {str(n): labels for n, labels in core_counts(r["M1"], r["weight_cells"], r["core_cells"], r["chip_cores"], network).items()}
    r["wall"] = {"network_s": round(t1 - t0, 1), "layout_s": round(t2 - t1, 1), "plan_s": round(time.time() - t2, 1)}
    return r


def pair(network, chip, state):
    path = pair_path(network, chip)
    if done(path, state):
        print(f"{path.name}: done before"); return 0
    r = {"format": "exp1-pair/1", "network": network, "chip": chip, "state": state}
    try:
        try:
            r.update(attempt_pair(network, chip, False))
        except Refused as e:
            if chip not in SPIKING or "weight_sign_granularity" in e.mark["reason"]:
                raise
            r["as_declared"] = e.mark
            r.update(attempt_pair(network, chip, True))
    except Refused as e:
        r["refusal"] = e.mark
    except Exception as e:
        r.update(error=f"{type(e).__name__}: {e}"[:2000], trace=traceback.format_exc()[-4000:])
    r["peak_gb"] = rss(); write_json(path, r)
    print(network, chip, "M1", r.get("M1"), "cores", list(r.get("cores", {})), "refusal", (r.get("refusal") or {}).get("reason", "")[:160], r.get("error", "")[:300], flush=True)
    return 1 if r.get("error") else 0


def reading(priced, k):
    ""
    law = priced.write_law; terms = {n: v for n, v in law["terms"].items() if v is not None}
    e2e, exposed = terms.get("e2e_latency_s"), terms.get("latency_write_exposed_s"); life = terms.get("lifetime_hours")
    verdicts = {v["name"]: v["verdict"] for v in law["verdicts"]}
    r = {"K": k, "terms": terms, "verdicts": verdicts, "refusals": {n: str(why)[:240] for n, why in law["refusals"].items()}}
    writes = priced.written_passes > 0
    r["life_met"] = True if not writes else None if life is None else life[1] >= LIFETIME_HOURS
    r["rate_met"] = None if e2e is None else 1.0 / e2e[1] >= RATE_HZ

    if e2e is not None and (exposed is not None or not writes):
        wall = 0.0 if not writes else exposed[1] * k
        least = least_batch(RATE_HZ, wall, e2e[1] - wall / k); r["least_batch_rate"] = least if math.isfinite(least) else "none"
    return r


def price(case, census, plan, cores, order):
    ""
    out, rows = [], []
    main = stores_of(case.chip)[0]
    for store, host in [(s, True) for s in stores_of(case.chip)] + [(main, False)]:
        for k in KS:
            platform = case.platform(cores, order, store, k, host)
            entry = {"store": store, "host": host}
            try:
                priced = by_name(lambda: LD.price_scheduled(case.network, census, plan, platform), "price")
                row = by_name(lambda: LD.ladder_row(case.network, census, priced, platform, SL.READING), "price")
            except Refused as e:
                out.append({**entry, "K": k, "refusal": e.mark}); continue
            entry.update(reading(priced, k))
            entry["write_to_compute"] = {axis: (row.get(axis) or {}).get("pi_over_k") for axis in ("time", "energy")}
            entry["least_batch_life"] = ((row.get("min_batch") or {}).get("k_endurance_census") or [None] * 3)[1]
            out.append(entry); rows.append({"store": store, "host": host, **row})
            writes = {"writing_passes": priced.written_passes, "written_bytes": priced.period_bytes, "most_writes_of_a_cell": priced.max_writes[0],
                      "live_bytes": (priced.carry or {}).get("peak_live_bytes")}
    return out, rows, writes


def point(network, chip, labels, state):
    base = json.loads(pair_path(network, chip).read_text())
    if base.get("refusal"):
        print(network, chip, "rejected as a pair"); return 0
    if not done(pair_path(network, chip), state):
        raise SystemExit(f"REFUSED: {pair_path(network, chip)} is not of this code")
    case, bad = Case(network, chip, base["departure"]), 0
    for cores, held in ((int(n), l) for n, l in base["cores"].items()):
        if held[0] not in labels:
            continue
        census = None; contents = {}
        for order in orders_at(network, held):
            path = OUT / "designs" / network / chip / f"{cores}_{order}.json"
            before = done(path, state)
            if before:
                contents[order] = (before.get("plan") or {}).get("content"); continue
            t0 = time.time()
            r = {"format": "exp1-design/1", "network": network, "chip": chip, "departure": base["departure"], "cores": cores, "budgets": held, "order": order,
                 "M1": base["M1"], "weight_cells": base["weight_cells"], "core_cells": base["core_cells"], "x_w": base["weight_cells"] / (cores * base["core_cells"]), "state": state}
            try:
                if census is None:
                    census = case.census(cores)
                t1 = time.time()
                plan, mark = SL.attempt(LIMIT, lambda clock: (clock.enter("schedule"), case.plan(census, cores, order, base["M1"]))[1])
                if mark:
                    r["over_limit"] = mark["above_budget"]
                else:
                    t2 = time.time(); r["plan"] = {"digest": digest_of(plan), "content": content_of(plan), **loaded(plan)}; contents[order] = r["plan"]["content"]
                    if order == "turn" and contents.get("shared") == contents["turn"]:
                        r["same_design_as"] = "shared"
                    else:
                        r["prices"], rows, writes = price(case, census, plan, cores, order); r["plan"].update(writes)
                        with gzip.open(path.parent / f".{path.stem}.tmp" if path.parent.mkdir(parents=True, exist_ok=True) else path.parent / f".{path.stem}.tmp", "wt") as f:
                            json.dump(rows, f, default=str)
                        os.replace(path.parent / f".{path.stem}.tmp", path.with_suffix(".rows.json.gz"))
                    r["wall"] = {"layout_s": round(t1 - t0, 1), "plan_s": round(t2 - t1, 1), "price_s": round(time.time() - t2, 1)}
            except Refused as e:
                r["refusal"] = e.mark
            except Exception as e:
                bad += 1; r.update(error=f"{type(e).__name__}: {e}"[:2000], trace=traceback.format_exc()[-4000:])
            r["peak_gb"] = rss(); write_json(path, r)
            print(network, chip, cores, held, order, {k: (r.get("plan") or {}).get(k) for k in ("passes", "writing_passes")}, r.get("wall"), "same as shared" if "same_design_as" in r else "",
                  (r.get("refusal") or {}).get("reason", "")[:150], r.get("error", "")[:300], flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    STATE = code_state()
    if STATE["changed"] and not os.environ.get("EXP1_ALLOW_CHANGED"):
        raise SystemExit(f"REFUSED: the worktree differs from its commit:\n{STATE['changed'][:600]}")
    if sys.argv[1] == "pair":
        sys.exit(pair(sys.argv[2], sys.argv[3], STATE))
    sys.exit(point(sys.argv[2], sys.argv[3], sys.argv[4].split(","), STATE))
