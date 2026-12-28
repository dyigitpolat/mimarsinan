""
import json, sys, numpy as np
from pathlib import Path
R = Path("records/revision/exploration/out/results"); G = {}
for f in sorted(R.glob("designs/*/*/*.json")):
    d = json.loads(f.read_text())
    if d.get("error") or d.get("refusal") or d.get("same_design_as") or "prices" not in d: continue
    main = next((p["store"] for p in d["prices"] if p["host"]), None)
    for p in d["prices"]:
        T = p.get("terms") or {}; mid = lambda k: (T.get(k) or [0, 0, 0])[1]
        if not p["host"] or p["store"] != main or p.get("refusal") or not T.get("e2e_latency_s") or not T.get("energy_per_inference_mj") or not T.get("energy_static_mj"): continue
        t, w, h = mid("e2e_latency_s"), mid("latency_write_exposed_s"), mid("latency_host_s") + mid("latency_host_link_s"); G.setdefault((d["network"], d["chip"], p["K"]), {})[(d["cores"], d["plan"]["content"])] = (d["cores"] / d["M1"], t - w - h, w, h, mid("energy_dynamic_mj"), mid("energy_write_mj"), mid("energy_static_mj") / t, mid("energy_host_mj"))
chips = sorted({k[1] for k in G}); out = dict(groups=len(G), draws=200)
for name, (a, b, c, d_) in {"factor 1.9 either way": (1 / 1.9, 1.9, 1 / 1.9, 1.9), "ranges of Fig. 8(c)": (1 / 3.98, 1 / .284, 1 / 2.581, 1 / .429)}.items():
    g = np.random.default_rng(20261228); ST = {}; lu = lambda lo, hi: float(np.exp(g.uniform(np.log(lo), np.log(hi))))
    for _ in range(200):
        fac = {q: [lu(a, b), lu(a, b), lu(a, b), lu(c, d_), lu(c, d_), lu(c, d_), lu(c, d_)] for q in chips}
        for (net, chip, K), v in G.items():
            A = np.array(sorted(v.values()))
            if len(A) < 3: continue
            def cost(f): t = A[:, 1] * f[0] + A[:, 2] * f[1] + A[:, 3] * f[2]; return t, A[:, 4] * f[3] + A[:, 5] * f[4] + A[:, 6] * f[5] * t + A[:, 7] * f[6]
            (t0, e0), (t1, e1) = cost([1] * 7), cost(fac[chip])
            for o, c0, c1 in (("time", t0, t1), ("energy", e0, e1)):
                for share in (1.0, .5, .25, .125):
                    ok = np.flatnonzero(A[:, 0] <= share * (1 + 1e-9))
                    if len(ok) < 2: continue
                    i, j = ok[np.argmin(c0[ok])], ok[np.argmin(c1[ok])]; s = ST.setdefault(o, dict(cases=0, changed=0, extra=[])); s["cases"] += 1
                    if c1[i] > c1[j] * (1 + 1e-9): s["changed"] += 1; s["extra"].append(float(c1[i] / c1[j] - 1))
    out[name] = {o: dict(cases=s["cases"], share_changed=s["changed"] / s["cases"], median_extra=float(np.median(s["extra"])) if s["extra"] else None, p95_extra=float(np.percentile(s["extra"], 95)) if s["extra"] else None) for o, s in ST.items()}; print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
