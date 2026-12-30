import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD, DATA = HERE / "data_version_2", HERE / "data"
PKG = Path("records/refinement")
TIME, BEST, FIT = PKG / "exploration_time", PKG / "best_schedules", PKG / "network_choice"


def old(name, folder=OLD):
    path = folder / f"{name}.json"
    return json.loads(path.read_text()), {"file": f"data/{name}.json of version 2" if folder == OLD else f"data/{name}.json",
                                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def record(path):
    path = Path(path)
    return json.loads(path.read_text()), {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write(name, doc):
    (DATA / f"{name}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


STEP_NAMES = {"One copy of each kernel, layer by layer": "Layer by layer", "+ layer copies": "+ Layer replication",
              "+ layers that share a load and run as a pipeline": "+ Layer pipeline", "+ overlapping inputs": "+ Batch pipeline",
              "+ writes and transfers beside the computation": "+ Concurrent writes", "+ shared barriers": "+ Barrier elimination"}

TABLE = (("R10-s128_128_256_256", "ResNet-10 (128, 128, 256, 256)", "ResNet-10", "a", "single"), ("R18-s64_128_168_176", "ResNet-18 (64, 128, 168, 176)", "ResNet-18", "b", "single"),
         ("R10-s128_224_256_256", "ResNet-10 (128, 224, 256, 256)", "ResNet-10", "c", "single"), ("R10-w100", "ResNet-10 x1", "ResNet-10 ×1", "", "multi"),
         ("R18-s56_112_192_384", "ResNet-18 (56, 112, 192, 384)", "ResNet-18", "d", "multi"), ("R18-w100", "ResNet-18 x1", "ResNet-18 ×1", "", "multi"))


WEIGHTS = {"R10-s128_128_256_256": "2.8", "R18-s64_128_168_176": "2.8", "R10-s128_224_256_256": "3.5", "R10-w100": "4.9", "R18-s56_112_192_384": "6.5", "R18-w100": "11.2"}


def samearea():

    t, t_src = record(BEST / "steps_both.json")
    steps = [{"label": STEP_NAMES[q["step"]], "record": q["step"], "origin": {"published": "known", "ours": "ours"}[q["origin"]], "time_us": q["better"]["time_us"], "reading": q["better"].get("time_from", "barrier elimination")}
             for q in t["steps"]]

    b, b_src = record(BEST / "barrier_dense.json")
    c, c_src = record(BEST / "out/p14/curves.json")
    lines = {}
    for cores in ("242", "740"):
        v = b[f"{cores} cores"]

        ref = {q["barrier_ns"]: min(q["every_pass_us"], q["every_sample_us"]) for q in v["points"]}
        alone = dict(map(tuple, c[f"with overlap|{cores}|ours, no layer stays|time"]["points"]))
        lines[cores] = {"points": [{"barrier_ns": n, "gain": ref[n] / alone[n]} for n in sorted(ref)]}
    ours, best = steps[-1]["time_us"], min(q["time_us"] for q in steps if q["origin"] == "known")
    at = next(q for q in lines["242"]["points"] if q["barrier_ns"] == 465)
    assert abs(best / ours / at["gain"] - 1) < 2e-3

    f, f_src = record(FIT / "fronts_overlap.json")
    q = f["panels_A_five_seeds"]["time"]
    fronts = {k: {a: q[k]["64"][a] for a in ("x", "y", "network")} for k in ("single", "multi")}
    seeds, s_src = record(FIT / "seeds.json")

    t6, t6_src = record(FIT / "table6.json")
    block = t6["a_batches"]
    t6_src = {**t6_src, "sha256_of": "the whole file when it was read", "field": "a_batches, chosen", "sha256_a_batches": hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest(),
              "rule": t6["rule"], "tree": t6["tree"]}
    table = []
    for key, name, short, mark, side in TABLE:
        times, acc = {}, None
        for K in ("1", "16", "64"):
            m = q[f"{side}_members"][K]
            i = m["network"].index(name)
            times[K], acc = m["x"][i], m["y"][i]
        assert key not in seeds["mean_accuracy"] or abs(seeds["mean_accuracy"][key] - acc) < 0.002
        w = block[key]
        chosen = {K: w["batches"][K]["chosen"]["time_us"] for K in ("1", "4", "16", "64", "256")}
        assert abs(w["accuracy_mean_seeds_1_to_5"] - acc) < 0.002 and (w["execution"] == "single load") == (side == "single")
        assert all(abs(chosen[K] / v - 1) < 2e-3 for K, v in times.items()), (key, chosen, times)
        table.append({"key": key, "network": name, "label": short, "mark": mark, "weights": WEIGHTS[key], "side": side, "accuracy": acc, "time_us": times["64"], "time_by_batch_us": chosen})
    write("fig_samearea", {
        "figure": "fig_samearea", "chip": "242 cores, batch 64, barrier 465 ns, 0.34 ns per written byte, unless a panel states another value", "split": "development, means of five training seeds",
        "steps": {"placeholder": False, "network": "ResNet-18 ×1", "unit": "us per inference", "rows": steps, "source": t_src},
        "barrier": {"placeholder": False, "what": "time of the best schedule without barrier elimination over ours, full-width ResNet-18 at batch 64", "lines": lines, "loihi_ns": [113, 465],
                    "loihi_source": "davies2018loihi Table 2", "source": dict(b_src, field="points/every_pass_us, every_sample_us", curves=c_src)},
        "fronts": {"placeholder": False, **fronts, "leads_at_us": [58.0, 100.0], "source": dict(f_src, field="panels_A_five_seeds/time/*/64"), "seeds": s_src},
        "table": table})
    write("fig_batchsize", {"figure": "fig_batchsize", "chip": "242 cores, barrier 465 ns, 0.34 ns per written byte", "split": "development, means of five training seeds",
                            "reloading": ["R10-w100", "R18-w100"], "single": ["R10-s128_224_256_256", "R18-s64_128_168_176"], "pair": ["R10-w100", "R10-s128_224_256_256"],
                            "table": table, "source": t6_src})


def batches():
    f, f_src = record(FIT / "fronts_overlap.json")
    q = f["panels_A_five_seeds"]
    fronts = {c: {side: {K: {a: q[c][side][K][a] for a in ("x", "y", "network")} for K in ("64", "16", "1")} for side in ("single", "multi", "single_members", "multi_members")}
              for c in ("time", "energy")}
    table = []
    for key, name, short, mark, side in TABLE:
        at = {c: {K: m["x"][m["network"].index(name)] for K, m in fronts[c][f"{side}_members"].items()} for c in fronts}
        m = fronts["time"][f"{side}_members"]["64"]
        table.append({"key": key, "network": name, "label": short, "mark": mark, "side": side, "accuracy": m["y"][m["network"].index(name)], **at})
    write("fig_fronts_batches", {"figure": "fig_fronts_batches", "chip": f["chip"], "split": "development, means of five training seeds",
                                 "units": {"time": "us per inference", "energy": "uJ per inference", "accuracy": "%"}, "fronts": fronts, "table": table,
                                 "sources": {"fronts": dict(f_src, field="panels_A_five_seeds")}})


def gains():
    d, d_src = old("fig_samearea")
    write("fig_gains", {"figure": "fig_gains", "what": "paired differences of the test accuracy (pp) of the training code, lower: one-sided 95% bound",
                        "gains": d["gains"], "sources": {"gains": d["sources"]["gains"], "old_file": d_src}})


def explored():
    d, _ = old("fig_space")
    write("fig_explored", {**d, "name": "fig_explored"})


def space():
    a, a_src = old("fig_area", DATA)
    res, r_src = record(TIME / "results.json")
    fig, f_src = record(TIME / "figdata.json")
    d, d_src = old("fig_space")

    steps = [{"id": "evaluation", "label": "Evaluation on images", "protocol": "E"}, {"id": "verification", "label": "Verification", "protocol": "S + C"},
             {"id": "mapping_building", "label": "Mapping and building", "protocol": "M + B"}, {"id": "cost", "label": "Cost estimates", "protocol": "P"}]
    totals, searches = res["totals"]["cpu"]["all plans"], []
    for i, label, row in (("each_evaluated", "All plans built and evaluated", "each plan evaluated"), ("every_verified", "All plans built and verified", "every plan verified"),
                          ("pareto_verified", "Pareto-optimal plans built and verified", "selected plans verified"),
                          ("selected_verified", "Selected plans built and verified", "least-time plan and the plan of Table VI verified")):
        t = totals[row]
        hours = {s["id"]: sum(t[k] for k in s["protocol"].split(" + ")) / 3600 for s in steps}
        assert abs(sum(hours.values()) * 3600 / t["total"] - 1) < 1e-9, row
        searches.append({"id": i, "label": label, "record": row, "plans_built": t["plans"], "hours": hours, "speedup": t["ratio"]})
    search = {"mock": False, "unit": "CPU-hours", "steps": steps, "reference": "each_evaluated", "focal": "selected_verified", "searches": searches,
              "source": dict(r_src, field="totals/cpu/all plans")}

    count, points, repeated = res["counts"], {}, {}
    assert count["distinct_plans"] == count["verified"] == 174 and count["outputs_that_differ"] == 0
    for p in fig["plans"]:
        assert p["verified"] and p["outputs_that_differ"] == 0
        for q in p["points_at_batch_64"]:
            if q["chip"] != "study_compass" or q["store"] not in ("one", "none"):
                continue
            new = {"plan": p["plan"], "group": {"one": "reloading", "none": "single"}[q["store"]], "cores": q["cores"], "core_area_mm2": q["core_area_mm2"],
                   "time_us": q["time_us"], "energy_uj": q["energy_uJ"]}
            at = (new["plan"], new["cores"])
            kept = points.get(at)
            assert kept is None or kept["group"] == new["group"]
            repeated[at] = repeated.get(at, 0) + 1
            if kept is None or (new["time_us"], new["energy_uj"]) < (kept["time_us"], kept["energy_uj"]):
                points[at] = new
    selected = {"least_time": res["least_time_plan"], "table": res["table_vi_plan"]}
    for at, q in points.items():
        q["selected"] = at in {(v, 242) for v in selected.values()}
    n = d["networks"][0]
    plans = {"mock": False, "network": "ResNet-18", "batch": 64, "chip": "study_compass, one DRAM device where weights are rewritten, none where they are loaded once",
             "rule": "one point per distinct plan and core count, at its fastest price where figdata.json holds several (they differ in the inter-pass buffer)",
             "accuracy_pct": n["accuracy"]["pct"], "accuracy_source": {**n["accuracy"], **d_src},
             "distinct_plans": len({q["plan"] for q in points.values()}), "verified": True, "outputs_that_differ": 0, "selected_plans": selected,
             "prices_in_figdata": sum(repeated.values()), "groups": [{"id": "reloading", "label": "Reloading"}, {"id": "single", "label": "Single load"}],
             "points": list(points.values()), "source": dict(f_src, field="plans/points_at_batch_64")}
    area = {"mock": False, "chip": "Generic 22 nm, 256 x 256 cores", "networks": [], "source": a_src}
    for net in a["ladder"]:
        rows = [r for r in net["rows"] if r["geometry"] == "256x256"]
        area["networks"].append({"label": net["label"], "member": net["member"],
                                 "rows": [{"passes": max(r["passes"], 1), "area_mm2": r["area_mm2"], "cores": r["cores"],
                                           "equal_outputs": r["status"] in ("reference", "equal"), "area_source": r["area_source"]} for r in rows]})
    once = next(x for x in a["dies"] if x.get("focus"))
    area["once"] = {"label": "Each weight stored once", "network": "ResNet-18", "area_mm2": once["mm2"], "source": once["source"]}
    write("fig_space", {"figure": "fig_space", "search": search, "plans": plans, "area": area})


def manifest():
    names = sorted(p.name for p in DATA.glob("*.json"))
    (DATA / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256((DATA / n).read_bytes()).hexdigest()}  {n}\n" for n in names))


if __name__ == "__main__":
    parts = {"samearea": samearea, "batches": batches, "gains": gains, "explored": explored, "space": space}
    if "--manifest" not in sys.argv:
        for name in sys.argv[1:] or parts:
            parts[name]()
    manifest()
