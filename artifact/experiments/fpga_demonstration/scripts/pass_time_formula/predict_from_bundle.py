""
import hashlib
import json
import sys


def main():
    host, bundle_path, capture_path, law_path, kind, samples, out_path = sys.argv[1:8]
    ks = [int(k) for k in sys.argv[8:]] or [1]
    sys.path.insert(0, host)
    import odin_board_driver as driver
    import odin_deployment_bundle as bundle
    import odin_deployment_encoding as encoding
    import odin_deployment_executor as ex
    import odin_spread_executor as spread

    document = ex.load_bundle(bundle_path)
    capture = json.load(open(capture_path))
    refined = kind.endswith(":refined")
    kind = kind.split(":")[0]
    law_doc = json.load(open(law_path))
    k = law_doc["refined_constants"][kind] if refined else law_doc["constants"][kind]
    sweep = {"stock": 512, "wide": 256}[kind]
    runs = {(int(r["sample"]), int(r["core"])): r for r in capture["runs"]}
    plans = {int(p["core"]): p for p in document["cores"]}
    cycles = int(document["cycles_per_sample"])
    length = int(document["chip_config"]["simulation_length"])
    enc = encoding.encoding_of_bundle(document)
    sample_ids = [int(e["index"]) for e in document["samples"]][: int(samples)]
    rasters = {int(e["index"]): e["entry_raster"] for e in document["samples"]}
    rows, mismatches = [], 0
    for s in sample_ids:
        outputs = {}
        for core in [int(c) for c in document["pass_order"]]:
            plan = plans[core]
            slots = ex.transcode_slots(document, plan, outputs, rasters[s])
            tokens = bundle.pass_stimulus_tokens(plan, slots, encoding=enc, sample=0, cycles_per_sample=cycles)
            sha = hashlib.sha256(bundle.tokens_to_bytes(tokens)).hexdigest()
            run = runs[(s, core)]
            mismatches += int(sha != run["stimulus_sha256"])
            events = [tuple(e) for e in run["events"]]
            counts = driver.fold_events(events, ex._run_dict(plan, cycles, length))
            outputs[core] = [tuple(counts.get((0, c, 0, n), 0) for n in range(int(plan["neurons"])))
                             for c in range(cycles)]
            c = ex.token_census(tokens, plan, enc)
            e_in = c["aer_spikes"] + c["aer_trefs"]
            constant = (k["c_pass"] + k["c_step"] * c["tag_ops"]) if "c_step" in k else k["c0"]
            law = (e_in * (sweep + k["h_in"]) + len(events) * k["h_out"]
                   + (c["clear_prefix_words"] // 4) * k["t_clear"] + c["wait_cycles"] + constant)
            pa = c["words"] / 3.0 * sweep + c["wait_cycles"]
            rows.append({"sample": s, "core": core, "law_resident": law, "law_as_run": law + k["as_run_load"],
                         "p_a_resident": pa, "p_a_as_run": pa + k.get("p_a_load", 0), "census": c,
                         "output_spikes": len(events)})
    by = {(r["sample"], r["core"]): r for r in rows}
    schedules = {}
    for K in ks:
        plan = spread.schedule(document, K)
        out = {}
        for field in ("law_resident", "law_as_run", "p_a_resident", "p_a_as_run"):
            total = 0.0
            for per_slot in plan:
                total += max((sum(by[(s, c)][field] for s in sample_ids for c in cores) for cores in per_slot),
                             default=0.0)
            out[field + "_ms_per_inference"] = 1e3 * total / 100e6 / len(sample_ids)
        out["passes_in_sequence"] = sum(max(len(c) for c in per_slot) for per_slot in plan)
        schedules[str(K)] = out
    result = {"bundle": {"name": document["name"], "self_hash": document["self_hash"]}, "kind": kind,
              "constants": k, "samples": sample_ids, "stimulus_sha_mismatches": mismatches, "passes": rows,
              "schedules": schedules}
    json.dump(result, open(out_path, "w"), indent=1)
    print(f"{document['name']}: {len(rows)} passes predicted, {mismatches} stimulus mismatches")
    for K, v in schedules.items():
        print(f"  K={K}: {v['passes_in_sequence']} in sequence, law {v['law_resident_ms_per_inference']:.3f} ms "
              f"resident, {v['law_as_run_ms_per_inference']:.3f} ms as run; P-A {v['p_a_resident_ms_per_inference']:.3f}"
              f" / {v['p_a_as_run_ms_per_inference']:.3f}")


if __name__ == "__main__":
    main()
