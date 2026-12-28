""
import hashlib
import json
import sys


def levels(document):
    plans = {int(p["core"]): p for p in document["cores"]}
    out = {}
    for core in [int(c) for c in document["pass_order"]]:
        producers = {int(r[0]) for r in plans[core]["routes"] if int(r[0]) >= 0}
        out[core] = 1 + max((out[p] for p in producers), default=-1)
    return out


def describe(path, reference=None):
    raw = open(path, "rb").read()
    d = json.loads(raw)
    final = {int(r["sample"]): r for r in d["expected"]["final"]}
    lv = levels(d)
    row = {
        "file": path, "file_sha256": hashlib.sha256(raw).hexdigest(), "name": d["name"],
        "self_hash": d["self_hash"], "passes": len(d["pass_order"]), "pass_order": d["pass_order"],
        "levels": max(lv.values()) + 1, "passes_per_level": [sum(1 for v in lv.values() if v == k)
                                                           for k in range(max(lv.values()) + 1)],
        "cores": [{"core": int(c["core"]), "neurons": int(c["neurons"]), "slots": len(c["routes"]),
                   "barrier_cycles": int(c["barrier_cycles"]), "level": lv[int(c["core"])]} for c in d["cores"]],
        "samples": len(final), "certified_samples": len(d["certification"]["samples"]),
        "frozen_accuracy": sum(1 for r in final.values() if int(r["predicted"]) == int(r["label"])) / len(final),
    }
    if reference is not None:
        ref = {int(r["sample"]): r for r in reference["expected"]["final"]}
        common = sorted(set(ref) & set(final))
        row["samples_compared"] = len(common)
        row["frozen_equal_to_reference"] = sum(
            1 for s in common if [int(v) for v in ref[s]["scores"]] == [int(v) for v in final[s]["scores"]]
            and int(ref[s]["predicted"]) == int(final[s]["predicted"]))
    return row


def main():
    out, ref_path, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    reference = json.load(open(ref_path))
    result = {"reference": describe(ref_path), "bundles": [describe(p, reference) for p in paths]}
    json.dump(result, open(out, "w"), indent=1)
    for row in [result["reference"]] + result["bundles"]:
        print(f"{row['name']:32s} passes {row['passes']:3d} levels {row['passes_per_level']} frozen acc "
              f"{row['frozen_accuracy']:.6f} equal to reference {row.get('frozen_equal_to_reference', '-')}"
              f"/{row.get('samples_compared', row['samples'])}")


if __name__ == "__main__":
    main()
