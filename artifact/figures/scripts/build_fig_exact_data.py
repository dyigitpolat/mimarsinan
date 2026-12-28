""
import hashlib, json, sys
P = "artifact/figures/data/fig_exact.json"; src = sys.argv[1]
r = json.load(open(src)); sha = hashlib.sha256(open(src, "rb").read()).hexdigest(); d = json.load(open(P))
assert r["target"] == 1000 and r["every_control_accepted_is_equal"] is True and all(c["accepted"] == 1000 for c in r["conditions"].values())
ROWS = [("H0", "Declared semantics", "H0", ""), ("H1-theta", "Equal stored values", "H1", "\u03b8"), ("R2", "Delivery delays", "R2", ""), ("R1", "Start steps", "R1", ""),
        ("H5-collapse", "Delivery across passes", "H5", "c"), ("R4", "Input encoding", "R4", ""), ("R6", "Producer order", "R6", ""), ("H8", "Exact counts, levels, sums", "H8", "")]
ROWS.sort(key=lambda w: -r["conditions"][w[0]]["differ"])
def row(i, label, stem, sub):
    c = r["conditions"][i]
    return {"id": i, "label": label, "tag_stem": stem, "tag_sub": sub, "differ": c["differ"], "of": c["accepted"], "unit": "differing of 1,000 deployments", "number": "bare",
            "share_pct": 100.0 * c["differ"] / c["accepted"], "status": "measured", "reason": "", "derived": "share = 100 x differing / accepted",
            "keys": [{"key": "single_" + i, "display": f"{c['differ']} of {c['accepted']:,}", "form": "adopted", "class": "MEASURED", "tier": "1", "head": "paper", "pending": False,
                      "what": f"{i} switched off alone, relay cores {'on' if c['relay_cores'] else 'off'}: accepted deployments that differ, every accepted paired control equal ({src}, sha256 {sha[:12]})"}],
            "note": "accepted deployments that differ, each with an equal paired control"}
assert {w[0] for w in ROWS} == set(r["conditions"])
d["controls"]["removed"] = [row(*w) for w in ROWS]; d["controls"]["other"] = []; d["controls"]["source"] = {"file": src, "sha256": sha}
json.dump(d, open(P, "w"), indent=1, ensure_ascii=False); open(P, "a").write("\n")
v = [c["differ"] for c in r["conditions"].values()]
for k, x, w in (("singlecount", "eight", "conditions switched off alone in the code"), ("singlediffer", f"{r['differ']:,}", "accepted deployments that differ, all eight tests"),
                ("singledecisions", f"{r['decision_changed']:,}", "of them, deployments with a changed decision"), ("singlerange", f"{min(v)} to {max(v)} of 1,000", "least and greatest count of one condition")):
    print(f"\\numkey{{{k}}}{{{x}}}{{{x}}}% {w} (single_conditions.json sha256 {sha[:12]}, tag tcad-rework-freeze-rc3)")


if len(sys.argv) > 2:
    rs = sys.argv[2]; q = json.load(open(rs)); shs = hashlib.sha256(open(rs, "rb").read()).hexdigest(); d = json.load(open(P))
    on, long_, net = q["hypothesis_on"], q["hypothesis_on_beyond_declared_window"], q["network_relation"]["per_semantics"]
    assert on["counterexamples"] == long_["counterexamples"] == 0 and all(net[s]["differ"] == 0 for s in ("synchronized_lif", "synchronized_ttfs", "value"))
    new = {"proptwo_lif": net["synchronized_lif"]["windows"], "proptwo_ttfs": net["synchronized_ttfs"]["windows"], "proptwo_value": net["value"]["windows"], "long": long_["admitted"]}
    for f in d["families"]:
        if f["id"] in new: f["compared"] = new[f["id"]]; f["differ"] = 0; f["keys"][0]["display"] = f"0 of {new[f['id']]:,}"; f["source"] = {"file": rs, "sha256": shs}
    d["families"].sort(key=lambda f: -f["compared"]); b = d["controls"]["baseline"]; b["of"] = on["admitted"]; b["keys"][1]["display"] = f"{on['admitted']:,}"; b["source"] = {"file": rs, "sha256": shs}
    json.dump(d, open(P, "w"), indent=1, ensure_ascii=False); open(P, "a").write("\n"); w = f"(screen/report.json sha256 {shs[:12]}, tag tcad-rework-freeze-rc3)"
    for k, x, t in (("screenaccepted", f"{on['admitted']:,}", "accepted random deployments of the toolchain as shipped, 0 differ"), ("screenbound", f"{-int(-on['upper_bound_95'] * 1e4 // 1) / 1e4:.4f}", "one-sided 95% upper bound of the differing share, rounded up"),
                    ("proptwostreamed", f"{net['streamed_lif']['differ']} of {net['streamed_lif']['instances']}", "streamed LIF single-pass programs that differ from the network"), ("proptwowindowed", f"{net['windowed_lif']['differ']} of {net['windowed_lif']['instances']}", "re-encoding variant, the same")):
        print(f"\\numkey{{{k}}}{{{x}}}{{{x}}}% {t} {w}")
