""
import json, sys, hashlib; from pathlib import Path
PB = Path("records/refinement/best_schedules"); BUF, BARS = (40, 64, 128, 256, 512, 1024), (113, 465); h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:12]; J = lambda p: json.load(open(PB / p)); watts = lambda N, dram=True: (5 + .05 * N + .25 + (39 if dram else 0)) * 1e-3
def found():
    ""
    for k in BUF:
        for b in BARS:
            for x in {json.dumps(x["keys"], sort_keys=True): x for L in J(f"out/buf/pl_{k}_{b}.json")["plans"].values() for x in L}.values(): yield k, b, "plain", "ours", x
            for s, q in J(f"out/buf/ov_{k}_{b}.json")["sides"].items():
                for L in q.values():
                    for x in L: yield k, b, "ov", s, x
def kk(x, k): return {**x["keys"], "carry_buffer_bytes": k * 1024, **({"carry_input_slots": 64} if x["keys"].get("batch_pipeline_slots", 1) > 16 else {})}
def line(x, b0, b): return float(x["t"]) + float(x["barriers"]) * (b - b0) * 1e-3
if sys.argv[1] == "jobs":
    Q = {}; T = {}
    for k, b0, kind, s, x in found():
        if s != "ours": continue
        for b in BARS: T.setdefault((k, b, kind), {})[h([k, x["keys"]])] = (line(x, b0, b), x)
    for (k, b, kind), q in T.items():
        for t, x in sorted(q.values(), key=lambda v: v[0])[:4]: keys = kk(x, k); i = f"buf{k}_" + h([k, keys]); Q.setdefault(kind, {})[i] = dict(id=i, arch="R18-w100", N=242, keys=keys, ks=[64], bars=list(BARS))
    for kind in ("plain", "ov"): (PB / f"out/buf/jobs_{kind}.json").write_text(json.dumps(list(Q.get(kind, {}).values()))); print(kind, len(Q.get(kind, {})))
else:
    sys.path.insert(0, str(PB / "scripts")); import cross14
    P = {}
    for kind in ("plain", "ov"):
        for f in (PB / f"out/buf/price_{kind}").glob("*.json"): r = json.load(open(f)); P[kind, r["id"]] = r
    out = []; F = list(found())
    for b in BARS:
        for k in BUF:
            o = []; c = dict(S1=[], S2=[])
            for k0, b0, kind, s, x in F:
                if k0 > k: continue
                if s != "ours": c[s].append((line(x, b0, b), x, k0)); continue
                r = P.get((kind, f"buf{k0}_" + h([k0, kk(x, k0)]))); v = r and r["bar"].get(str(b), {}).get("64")
                if v and v.get("time_us"): o.append((v["time_us"], x, k0, kind, r))
            z = cross14.recs(242, 64, b); o += [(r["t"], r, 40, r["src"], None) for r in z["ours"]]
            for s in c: c[s] += [(r["t"], r, 40) for r in z[s]]
            c["S2"] += [(d["least_declared_estimate"], None, k_) for k_ in BUF if k_ <= k for d in [J(f"out/buf/same_{k_}_{b}.json")]]
            a, p, q = min(o, key=lambda v: v[0]), min(c["S1"], key=lambda v: v[0]), min(c["S2"], key=lambda v: v[0]); y = a[1]
            sm = min(J(f"out/buf/same_{k_}_{b}.json")["time_us"] for k_ in BUF if k_ <= k)
            out.append(dict(buffer_KB=k, barrier_ns=b, every_pass_us=p[0], every_sample_us=q[0], ours_us=a[0], gain=min(p[0], q[0]) / a[0], every_sample_with_our_rule_for_writes_us=sm, gain_with_that_rule=min(p[0], sm) / a[0], better="every pass" if p[0] < q[0] else "every sample", products_per_barrier=y["D"], overlapping_inputs=y["B"], layers_that_stay=len(y["stay"]) if isinstance(y.get("stay"), (list, tuple)) else y.get("stay", 0), overlap=y.get("opt", "") if a[3] in ("ov", "overlap") else "", found_at_KB=a[2], reference_found_at_KB=dict(every_pass=p[2], every_sample=q[2]), area_mm2=(a[4] or {}).get("bar", {}).get(str(b), {}).get("64", {}).get("area_mm2"), peak_B=a[4] and a[4].get("peak_B")))
    for b in BARS:
        for f in ("every_pass_us", "every_sample_us", "ours_us"): v = [x[f] for x in out if x["barrier_ns"] == b]; assert all(y <= x * (1 + 1e-9) for x, y in zip(v, v[1:])), (b, f, v)
    (PB / "buffer_sweep.json").write_text(json.dumps(dict(what="full-width ResNet-18, 242 cores, batch 64, time per inference in us, overlap allowed on both sides, both sides searched again at every point", source="ours: prices of the toolchain; the reference: our estimates", refusals={i: r["refusal"][:200] for i, r in P.items() if r.get("refusal")} and [r["refusal"][:200] for r in P.values() if r.get("refusal")][:5], points=out), indent=1))
    for x in out: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
