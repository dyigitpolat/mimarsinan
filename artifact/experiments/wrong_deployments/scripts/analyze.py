""
import json, os, sys, collections, statistics as st
from pathlib import Path
D = Path(os.environ["D"]); rows = [json.loads(p.read_text()) for p in sorted((D / (sys.argv[1] if len(sys.argv) > 1 else "out/rows")).glob("*.json"))]
DATA = lambda n: "CIFAR-100" if n in ("resnet18q", "dense13") or n.startswith("int-") else "MNIST"; TOL = (0.1, 0.25, 0.5, 1.0); out = []
for r in rows:
    base = {"kind": r["kind"], "network": r["network"], "data": DATA(r["network"]), "rule": r["rule"], "seed": r["seed"], "draws_refused": len(r.get("refused", []))}
    if "off" not in r: out.append({**base, "outcome": "every draw refused"}); continue
    f, c, d = r["off"], r.get("on"), r["draw"]; n = f["images"]; delta = f["correct"] - f["correct_reference"]; wrong = f["codes_differ"] > 0 or f["class_outputs_differ"] > 0
    out.append({**base, "outcome": "wrong outputs" if wrong else "equal outputs", "variant": d["semantics"], "cores": d["cores"], "passes": f["passes"], "budget": d.get("budget"), "relabel": d.get("relabel"), "images": n, "codes": f["codes"], "codes_differ": f["codes_differ"], "class_outputs_differ": f["class_outputs_differ"],
        "images_with_a_difference": f["images_with_a_difference"], "classes_differ": f["classes_differ"], "correct": f["correct"], "correct_reference": f["correct_reference"], "accuracy_change_pp": round(100 * delta / n, 3), "lost": f["lost"], "gained": f["gained"], "outputs_digest": f.get("outputs_digest"),
        "passes_accuracy_test": {**{f"{t}": bool(100 * delta >= -t * n) for t in TOL}, "exact": bool(delta >= 0)}, "passes_two_sided": {**{f"{t}": bool(abs(100 * delta) <= t * n) for t in TOL}, "exact": delta == 0},
        "static_rejected": f["static"].get("rejected"), "static_violated": f["static"].get("violated"), "static_check": f["static"].get("check"), "place": r.get("place"),
        "control": None if c is None else ({"refused": c["refused"]} if "refused" in c else {"equal": c["codes_differ"] == 0 and c["class_outputs_differ"] == 0, "images": c["images"], "rejected": c["static"].get("rejected"), "verified_for_every_input": c["static"].get("verified"), "violated": c["static"].get("violated")})})
(D / "results.json").write_text(json.dumps({"tree": "b729db36", "rows": out}, indent=0))


def line(name, w):
    n = len(w); k = lambda f: sum(bool(f(r)) for r in w); d = sorted(r["accuracy_change_pp"] for r in w)
    if not n: return f"{name:34} 0"
    return (f"{name:34} {n:4} | " + " ".join(f"{k(lambda r: r['passes_accuracy_test'][str(t)]):4}" for t in (0.1, 0.25, 0.5, 1.0, "exact")) + " | " + " ".join(f"{k(lambda r: r['passes_two_sided'][str(t)]):4}" for t in (0.1, 0.25, 0.5, 1.0, "exact"))
            + f" | same classes {k(lambda r: r['classes_differ'] == 0):3} | static {k(lambda r: r['static_rejected']):4} | dacc min {d[0]:7.2f} med {st.median(d):6.2f} max {d[-1]:6.2f} | classes changed med {100 * st.median(r['classes_differ'] / r['images'] for r in w):5.2f}% | codes med {100 * st.median(r['codes_differ'] / r['codes'] for r in w):5.1f}% | images med {100 * st.median(r['images_with_a_difference'] / r['images'] for r in w):5.1f}% | digests {len({(r['network'], r['variant'], r['outputs_digest']) for r in w})}")


print("one-sided: passes at 0.1 0.25 0.5 1.0 exact | two-sided at the same")
for kind in ("rule", "fault"):
    R = [r for r in out if r["kind"] == kind]; W = [r for r in R if r["outcome"] == "wrong outputs"]; E = [r for r in R if r["outcome"] == "equal outputs"]
    print(f"\n== {kind}: rows {len(R)}, refused {sum(r['outcome'] == 'every draw refused' for r in R)}, equal outputs {len(E)} (static rejects {sum(bool(r['static_rejected']) for r in E)}), wrong {len(W)}")
    C = [r["control"] for r in R if r.get("control")]; print("controls", len(C), "refused", sum("refused" in c for c in C), "equal", sum(c.get("equal", False) for c in C), "rejected", sum(bool(c.get("rejected")) for c in C), "verified for every input", sum(bool(c.get("verified_for_every_input")) for c in C), "| rejected by network", dict(collections.Counter((r["network"], tuple(r["control"].get("violated") or ())) for r in R if r.get("control") and r["control"].get("rejected"))))
    print(line("all", W))
    for data in ("CIFAR-100", "MNIST"): print(line(data, [r for r in W if r["data"] == data]))
    for rule in sorted({r["rule"] for r in R}):
        print(line(rule, [r for r in W if r["rule"] == rule]))
        for data in ("CIFAR-100", "MNIST"): print(line("   " + data, [r for r in W if r["rule"] == rule and r["data"] == data]))
        print("      by network (wrong of drawn):", {n: f"{sum(r['network'] == n for r in W if r['rule'] == rule)}/{sum(r['network'] == n for r in R if r['rule'] == rule)}" for n in sorted({r["network"] for r in R if r["rule"] == rule})})
    missed = [r for r in W if not r["static_rejected"]]; print("wrong and not rejected:", [(r["rule"], r["network"], r["seed"], r["static_check"]) for r in missed])

W = [r for r in out if r["kind"] == "rule" and r["outcome"] == "wrong outputs"]
print("\n== shares of wrong deployments that pass (rules)")
for name, sel in (("all", W), ("CIFAR-100", [r for r in W if r["data"] == "CIFAR-100"]), ("MNIST", [r for r in W if r["data"] == "MNIST"]), *((n, [r for r in W if r["network"] == n]) for n in ("resnet18q", "dense13", "res10", "dense7", "lenet5", "cnn4", "cnn8", "mlp4", "mlp8"))):
    if not sel: continue
    seen = {}
    for r in sel: seen.setdefault((r["network"], r["variant"], r["outputs_digest"], r["images"]), r)
    u = list(seen.values()); share = lambda rs, key, t: sum(r[key][t] for r in rs) / len(rs); rules = sorted({r["rule"] for r in sel})
    print(f"{name:10} n {len(sel):3} " + " ".join(f"{t}: {100 * share(sel, 'passes_accuracy_test', t):.0f}%/{100 * share(sel, 'passes_two_sided', t):.0f}%" for t in ("0.1", "0.25", "0.5", "1.0", "exact")) + f" | different outputs {len(u)}: 0.5: {100 * share(u, 'passes_accuracy_test', '0.5'):.0f}%/{100 * share(u, 'passes_two_sided', '0.5'):.0f}% | mean over {len(rules)} rules at 0.5: {100 * st.mean(share([r for r in sel if r['rule'] == q], 'passes_accuracy_test', '0.5') for q in rules):.0f}%/{100 * st.mean(share([r for r in sel if r['rule'] == q], 'passes_two_sided', '0.5') for q in rules):.0f}%"
          + f" | gain {sum(r['correct'] > r['correct_reference'] for r in sel)}, same {sum(r['correct'] == r['correct_reference'] for r in sel)}, lose {sum(r['correct'] < r['correct_reference'] for r in sel)} | lose more than 1 point {sum(r['accuracy_change_pp'] < -1 for r in sel)}")
why = collections.Counter(x["why"].split(":")[0] for r in rows for x in r.get("refused", [])); print("refused draws", sum(why.values()), dict(why.most_common(12)))
