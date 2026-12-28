""
from __future__ import annotations

import json
import sys


def main() -> int:
    host, bundle_path, capture_path, out_path = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    sys.path.insert(0, host)
    import odin_board_driver as driver
    import odin_deployment_bundle as bundle
    import odin_deployment_encoding as encoding
    import odin_deployment_executor as executor

    document = json.load(open(bundle_path))
    capture = json.load(open(capture_path))
    answers = {(int(r["core"]), int(r["sample"])): r["events"] for r in capture["runs"]}
    enc = encoding.encoding_of_bundle(document)
    cycles = int(document["cycles_per_sample"])
    length = int(document["chip_config"]["simulation_length"])
    rasters = {int(e["index"]): e["entry_raster"] for e in document["samples"]}
    samples = sorted(rasters)[:limit] if limit else sorted(rasters)
    plans = bundle.pass_plans(document)
    rows = []
    for sample in samples:
        outputs = {}
        for plan in plans:
            core = int(plan["core"])
            slots = executor.transcode_slots(document, plan, outputs, rasters[sample])
            tokens = bundle.pass_stimulus_tokens(plan, slots, encoding=enc, sample=0, cycles_per_sample=cycles)
            census = executor.token_census(tokens, plan, enc)
            events = [tuple(e) for e in answers[(core, sample)]]
            run = executor._run_dict(plan, cycles, length)
            counts = driver.fold_events(events, run)
            outputs[core] = [tuple(counts.get((0, c, bundle.PASS_CORE, n), 0) for n in range(int(plan["neurons"])))
                             for c in range(cycles)]
            rows.append({"sample": sample, "core": core, "neurons": int(plan["neurons"]),
                         "latency": int(plan["latency"]), "stimulus_words": len(tokens),
                         "capture_events": len(events), "census": census,
                         "program_words": int(plan.get("program_words") or 0)})
    doc = {"bundle": bundle_path, "bundle_self_hash": document.get("self_hash"),
           "pass_order": document["pass_order"], "cycles_per_sample": cycles,
           "cores": [{"core": int(p["core"]), "neurons": int(p["neurons"]), "latency": int(p["latency"]),
                      "clear_prefix_words": len(p["clear_prefix"]),
                      "program_words": int((c.get("program") or {}).get("words") or 0),
                      "used_neurons": c.get("used_neurons"),
                      "fanin_slots": 1 + max((i for i, r in enumerate(c.get("routes") or []) if r[0] != -1), default=-1)}
                     for p, c in zip(plans, [next(cc for cc in document["cores"] if int(cc["core"]) == int(p["core"]))
                                             for p in plans])],
           "pass_rows": rows}
    doc["max_fanin_slots"] = max(c["fanin_slots"] for c in doc["cores"])
    json.dump(doc, open(out_path, "w"), indent=0)
    print(f"{bundle_path}: {len(rows)} passes over {len(samples)} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
