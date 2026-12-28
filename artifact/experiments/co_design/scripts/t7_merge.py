""
import json, sys; from pathlib import Path
S = json.loads(Path(sys.argv[1]).read_text()); J = {j["id"]: j for j in json.loads(Path(sys.argv[2]).read_text())}; D = Path(sys.argv[3]); by = {(r["arch"], r["chip"], r["cores"], r["arm"], r["K"]): r for r in S}; n = miss = 0; dev = {"before the idle term": 0.0, "nominal, one device": 0.0}; bad = []
for i, j in J.items():
    f = D / f"{i}.json"
    if not f.exists(): miss += 1; continue
    q = json.loads(f.read_text())
    if q.get("error") or q.get("refusal"): bad.append((i, q.get("error") or q.get("refusal"))); continue
    for K in (1, 16, 64):
        r = by.get((j["arch"], j["tile"], j["N"], j["arm"], K)); u = q["k"].get(f"study|undeclared|{K}")
        if r is None or not u or not u.get("t_us"): continue
        dev["before the idle term"] = max(dev["before the idle term"], *(abs(a / b - 1) for a, b in zip([x / 1e6 for x in u["t_us"]] + [x / 1e3 for x in u["e_uJ"]], r["t0"] + r["e0"])))
        for d, s in ((1, "one"), (8, "eight")):
            v = (q["k"].get(f"study|{s}|{K}") if r["written"] else u)
            if v and v.get("t_us"):
                if d == 1: dev["nominal, one device"] = max(dev["nominal, one device"], abs(v["t_us"][1] / 1e6 / r["t1"][1] - 1), abs(v["e_uJ"][1] / 1e3 / r["e1"][1] - 1))
                r[f"t{d}"], r[f"e{d}"] = [x / 1e6 for x in v["t_us"]], [x / 1e3 for x in v["e_uJ"]]
        r["t0"], r["e0"] = [x / 1e6 for x in u["t_us"]], [x / 1e3 for x in u["e_uJ"]]; r["priced_by_the_tree"] = True; n += 1
S = [r for r in S if r["area"] <= 33.264 * (1 + 1e-9)]
Path(sys.argv[4]).write_text(json.dumps(S)); info = dict(rows=len(S), priced_by_the_tree=n, jobs_missing=miss, refused=bad[:10], largest_relative_difference=dev); Path(sys.argv[4]).with_suffix(".info.json").write_text(json.dumps(info, indent=1)); print(info)
