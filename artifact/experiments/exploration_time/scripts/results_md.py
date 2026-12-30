""
import json, sys, collections, statistics as st
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text()); h = lambda s: f"{s / 3600:.1f}" if s >= 360 else f"{s / 3600:.2f}"; o = []; T = d["totals"]
def table(title, X):
    o.append(f"\n**{title}** (hours)\n\n| Way | Plans built | P | M | B | S | C | E | Total | Ratio |\n|---|---|---|---|---|---|---|---|---|---|"); names = {"each plan evaluated": "Each plan evaluated", "every plan verified": "Every plan verified, one evaluation", "selected plans verified": "Pareto-optimal plans verified, one evaluation", "least-time plan and the plan of Table VI verified": "Least-time plan and plan of Table VI verified, one evaluation", "the plan of Table VI verified": "Plan of Table VI verified, one evaluation"}
    for n, q in X.items(): o.append(f"| {names[n]} | {q['plans']} | " + " | ".join(h(q[c]) if q[c] else "0" for c in "PMBSCE") + f" | {h(q['total'])} | {q['ratio']:.2f} |")
table("All plans, CPU time", T["cpu"]["all plans"]); table("Plans with one input in flight, CPU time", T["cpu"]["plans with one input in flight"]); table("Plans with one input in flight, CPU time, the reference's sampled run counted once", T["cpu"]["plans with one input in flight, the reference's sampled run once"]); table("All plans, CPU time, the reference's sampled run counted once", T["cpu"]["all plans, the reference's sampled run once"])
if "GPU for E and C, wall" in T: table("All plans, E and C on an A100, wall time (estimated from four plans)", T["GPU for E and C, wall"]["all plans"]); table("Plans with one input in flight, E and C on an A100, wall time", T["GPU for E and C, wall"]["plans with one input in flight"]);
o.append("\n**Seconds per plan, CPU time**\n\n| Plans | | B | S | C, deployment | C, reference | E |\n|---|---|---|---|---|---|---|")
for k in sorted({p["inputs_in_flight"] for p in d["plans"]}):
    X = [p["time"]["cpu"] for p in d["plans"] if p["inputs_in_flight"] == k]
    o.append(f"| {k} in flight ({len(X)}) | median (least to greatest) | " + " | ".join(f"{st.median(x[c] for x in X):,.0f} ({min(x[c] for x in X):,.0f} to {max(x[c] for x in X):,.0f})" for c in ("B", "S", "C_deployment", "C_reference", "E")) + " |")
Path(sys.argv[2]).write_text("\n".join(o) + "\n"); print("\n".join(o))
F = dict(note="One entry per distinct plan of the trained full-width ResNet-18. Points: nominal cost at batch 64, one entry per chip description, store and core count. Seconds: CPU time on one thread of an EPYC 7763.", plans=[{k: p[k] for k in ("plan", "digest", "geometry", "mapping", "cores", "inputs_in_flight", "passes", "loading_passes", "searches", "verified", "outputs_that_differ", "on_a_front", "points_at_batch_64")} | {"seconds": p["time"]["cpu"]} for p in d["plans"]], bars={n: {m: {c: q[c] / 3600 for c in "PMBSCE"} for m, q in X.items()} for n, X in T["cpu"].items()}, bars_gpu={n: {m: {c: q[c] / 3600 for c in "PMBSCE"} for m, q in X.items()} for n, X in T.get("GPU for E and C, wall", {}).items()})
Path(sys.argv[3]).write_text(json.dumps(F, indent=0))
