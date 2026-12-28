""
import json, sys
from pathlib import Path
OUT = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent; load = lambda p: json.loads(Path(p).read_text())
exp = load(HERE.parent / "exploration" / "out" / "exp1.json"); plans, confs = exp["v5_plans"], exp["v5_configurations"]
digests = {n: load(OUT / "digests" / f"digests_{n}.json") for n in ("C1", "S1", "ViT") if (OUT / "digests" / f"digests_{n}.json").exists()}
sealed = {(j["id"], j["argv"][-1], tuple(j["covers_cores"])) for j in load(HERE / "jobs.json") if "covers_cores" in j}
if sealed != {(f"{p['network']}_{min(p['cores'])}_{p['order']}", p["plan"], tuple(p["cores"])) for p in plans}: sys.exit("REFUSED: exp1.json lists other plans than the sealed job list")
import hashlib
source = {"file": "exploration/out/exp1.json", "sha256_when_sealed": "32c6fe96a33e680402ebe58cc49015d3412bd419566d52fe09aaa35929b23a73", "sha256_now": hashlib.sha256((HERE.parent / "exploration" / "out" / "exp1.json").read_bytes()).hexdigest(), "plans_equal_the_sealed_job_list": True}
STRICT = "verified for every input"; rows, missing, states = [], [], set()
for p in plans:
    name = f"{p['network']}_{min(p['cores'])}_{p['order']}"; f = OUT / "plans" / f"{name}.json"
    if not f.exists(): missing.append(name); continue
    r = load(f); c, s, o = r.get("comparison") or {}, r.get("static") or {}, r.get("outputs") or {}; states.add(json.dumps(r["state"], sort_keys=True)); b, e = c.get("built") or {}, c.get("estimate") or {}
    strict = bool((s.get("verified_for_every_input") or {}).get("theorem1")) and str(s.get("theorem1", "")).startswith(STRICT) and not s["open"]["theorem1"]
    lf = OUT / "loads" / f"{name}.json"; l = load(lf) if lf.exists() else {}; L = lambda k: {"built": (l.get("built") or {}).get(k), "estimate": (r.get("plan") or {}).get(k)}
    built = r.get("ended") in ("complete",) and c.get("agree") is True and all(c["equal"].values()) and l.get("equal") is True and l.get("program_sha256_equal") is True
    rows.append({"network": p["network"], "order": p["order"], "cores": p["cores"], "x_w": p["x_w"], "built_at_cores": min(p["cores"]), "built_at_x_w": r.get("x_w"), "record": r["record"], "ended": r.get("ended"), "error": r.get("error") or r.get("refusal"),
                 "digest_expected": p["plan"], "digest_found": r["digest"]["found"], "digest_equal": r["digest"]["equal"] and r["digest"]["expected"] == p["plan"],
                 "passes": {"built": b.get("passes"), "estimate": e.get("passes"), "exp1": p["passes"]}, "writing_passes": {"built": b.get("writing_passes"), "estimate": e.get("writing_passes"), "exp1": p["writing_passes"]},
                 "most_cores_in_a_pass": {"built": b.get("most_cores"), "estimate": e.get("most_cores")}, "loading_passes": L("loading_passes"), "cores_loaded": L("cores_loaded"), "cells_loaded": L("cells_loaded"), "written_bytes": {"built": b.get("written_bytes"), "estimate": e.get("written_bytes")},
                 "equal_pass_by_pass": c.get("equal"), "built": built, "host_operations": sum((r.get("built") or {}).get("host_operations", {}).values()), "host_kernel_evaluation": r.get("host_kernel_evaluation"),
                 "verdict": s.get("theorem1"), "verified_for_every_input": strict, "open_reasons": (s.get("open") or {}).get("theorem1"), "proposition2": s.get("proposition2"), "proposition2_open_reasons": (s.get("open") or {}).get("proposition2"), "failures": s.get("failures"),
                 "images": o.get("images"), "outputs": o.get("outputs"), "outputs_differ": o.get("outputs_differ"), "max_abs_difference": o.get("max_abs_difference"), "equal": o.get("outputs_differ") == 0 and (o.get("images") or 0) >= 64 and (o.get("distinct_values") or 0) > 1,
                 "outputs_differ_from_the_row_with_the_accuracy": (r.get("against_the_row_with_the_accuracy") or {}).get("outputs_differ"), "wall_s": r.get("wall_s"), "steps_s": r.get("steps_s"), "peak_gb": r.get("peak_gb"), "program": r.get("program"), "row": str(f),
                 **({"note": "the document leaves out two trained grids (trans1_pool, trans2_pool)"} if p["network"] == "S1" else {})})
found = [{"network": n, **c} for n, d in digests.items() for c in d["configurations"]]; states |= {json.dumps(d["state"], sort_keys=True) for d in digests.values()}
count = lambda ds: {"plans": len(ds), "digest_equal": sum(r["digest_equal"] for r in ds), "built": sum(r["built"] for r in ds), "verified_for_every_input": sum(r["verified_for_every_input"] for r in ds), "equal": sum(r["equal"] for r in ds), "all_four": sum(r["digest_equal"] and r["built"] and r["verified_for_every_input"] and r["equal"] for r in ds)}
out = {"format": "v5/1", "record": all(r["record"] for r in rows) and all(d["record"] for d in digests.values()), "states": [json.loads(s) for s in sorted(states)], "protocol_sha256": (HERE / "PROTOCOL.sha256").read_text().split()[0],
       "source": source, "text": {"plans_expected": len(plans), "missing": missing, **count(rows), "by_network": {n: count([r for r in rows if r["network"] == n]) for n in ("C1", "S1", "ViT")}, "configurations_expected": len(confs), "configurations_planned_again": len(found), "configurations_with_an_equal_digest": sum(c["equal"] for c in found),
                "exceptions": [{"plan": f"{r['network']}_{r['built_at_cores']}_{r['order']}", **{k: r[k] for k in ("ended", "error", "digest_equal", "built", "verified_for_every_input", "equal", "verdict", "open_reasons")}} for r in rows if not (r["digest_equal"] and r["built"] and r["verified_for_every_input"] and r["equal"])]},
       "plans": rows, "configurations": found, "accuracy": {"C1": exp["networks"][0]["accuracy"], "S1": load(sys.argv[2]) if len(sys.argv) > 2 else None, "ViT": exp["networks"][2]["accuracy"]}}
tmp = OUT / "v5.json.tmp"; tmp.write_text(json.dumps(out, indent=1, default=str)); tmp.replace(OUT / "v5.json"); print(json.dumps(out["text"], indent=1)[:4000]); print("states", len(states), "record", out["record"])
