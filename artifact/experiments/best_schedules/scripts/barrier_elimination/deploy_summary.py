""
import json, glob, pickle
SH = "records/refinement/barrier_elimination/"; NO = json.load(open(SH + "out/notes.json")); R = [json.load(open(f)) for f in sorted(glob.glob(SH + "deploy/run/rows/*B8*/shared.json"))]; N = {"C1": "Full width", "C2": "Width 1/sqrt2", "FN": "ResNet-10", "C3": "Half width"}
o = ["| Design, seed | Passes, barriers (run) | Loads per batch | Static verification | Outputs that differ, of 500,000 | Batch of 64 in the stated order | All conditions |", "|---|---|---|---|---|---|---|"]; good = {}
for r in sorted(R, key=lambda r: (r["seed"], r["tag"])):
    q = r["pipeline"]["run_in_pass_order"]; ok = all(r["conditions"].values()); good.setdefault(r["tag"], []).append((r["seed"], ok)); p = r["program"]
    o.append(f"| {N[r['row'][:2]]}, seed {r['seed']} | {p['passes per run']['built']:,}, {p['barriers per run']['built']:,} | {q['loads']} | {'Theorem 1 for every input' if r['static_check']['theorem1']['verified_for_every_input'] else 'NOT VERIFIED'} | {r['outputs']['differ']} | {q['differ_from_the_run_input_by_input']} differ, buffer {q['most_values_in_the_buffer'] // 2:,} B | {'met' if ok else 'NOT MET: ' + ', '.join(k for k, v in r['conditions'].items() if not v)} |")
E = {}
for f in glob.glob(SH + "out/b40/s/*_N242_*.pkl"): d = pickle.load(open(f, "rb")); E[(d["arch"], d["side"])] = d["evaluations"]
eff = ", ".join(f"{n} {E[k]:,}" for n, k in (("width 1/sqrt2", ("R18-w071", "rewrite")), ("full width", ("R18-w100", "rewrite")), ("ResNet-10", ("R10-s128_224_256_256", "once")), ("near network", ("R18-s64_128_128_256", "once")))) + ". A single-load network has one group of layers instead of about 110, and gets 25 times the evaluations per group."
built = "\n".join(o) + "\n\n" + NO["built"]; json.dump(dict(conclusion=NO["conclusion"], fronts=NO["fronts"], tests=NO["tests"], built=built, effort=eff, open=NO["open"], rows={t: v for t, v in good.items()}), open(SH + "deploy_summary.json", "w"), indent=1); print(built); print(eff)
