""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
HERE = Path(__file__).resolve().parent; LIMIT, HOURS = (json.loads((HERE / "limits.json").read_text())[k] for k in ("memory_gb", "hours"))
ROSTER = json.loads((HERE / "roster.json").read_text()); A = json.loads((HERE.parent / "published_compilers" / "results.json").read_text())["sets"]["A"]
SIZES = {n: json.loads((HERE / "sizes" / f"{n}.json").read_text()) for n in (m["network"] for m in ROSTER)}
SURVEY = {}
for l in open("/work/research/earlier_study/experiments/mapping_census/records/full/rows.jsonl"):
    r = json.loads(l)
    if r["chip"] == "generic_estimated_22nm" and r["budget"] == "declared" and r["row"].get("layout_wall_s"): SURVEY[r["member"]] = max(0.0, r["chip_wall_s"] - r["row"]["layout_wall_s"])
probes = {}
for f in json.loads((HERE / "probes.json").read_text()):
    r = json.loads((HERE / f).read_text()); assert r["ended"] == "complete", f; probes[(r["kind"], r["network"], r["side"])] = r


def features(kind, n, side):
    s = SIZES[n][f"{kind}:{side}"]; return np.array([1.0, s["axons"] / 1e6, s["cells"] / 1e9, s["softcores"] / 1e3, s["weights"] / 1e8])


def model(kind, value):
    X = np.array([features(*k) for k in probes if k[0] == kind]); y = np.array([value(r) for k, r in probes.items() if k[0] == kind]); w, _ = nnls(X / y[:, None], np.ones(len(y))); return w, (X @ w) / y


PLANS = json.loads((HERE / "plan_times.json").read_text())
CENSUS = json.loads((HERE / "neurram_times.json").read_text())


def schedule(kind, n, side):
    if f"{kind}:{n}:{side}" in PLANS: return PLANS[f"{kind}:{n}:{side}"]
    slow = SURVEY.get(n, 0.0); grow = 3 if side > 200 and not n.startswith(("vit", "swin", "convnext", "maxvit")) else 1
    if n.startswith(("swin", "convnext", "maxvit")): slow = {"swin": 600, "conv": 300, "maxv": 900}[n[:4]] * SIZES[n][f"{kind}:{side}"]["softcores"] / 4e4
    return 2 * grow * slow


work = lambda r: sum(v for k, v in r["steps"].items() if not k.startswith("schedule"))
fit = {k: (model(k, work), model(k, lambda r: r["peak_gib"])) for k in ("integer", "real")}; jobs = []
for m in ROSTER:
    n, runs = m["network"], []
    if m["converts"]: runs.append(("integer", m["side"]))
    runs += [("real", m["full"])] + ([("real", 32)] if n in A else [])
    for kind, side in runs:
        x = features(kind, n, side); (wt, _), (wm, _) = fit[kind]; est = float(x @ wt) + schedule(kind, n, side); peak = float(x @ wm)
        above = m["converts"] and (peak > LIMIT or est > HOURS * 3600)
        if above: est, peak = 60 + 40 * x[1] / 10 + schedule(kind, n, side), 30.0
        if not m["converts"]: est, peak = 1.5 * CENSUS[n][0], 1.2 * CENSUS[n][1]
        jobs.append({**({"plan_only": True, "env": {"C2_PLAN_ONLY": "1"}} if above else {}), "id": f"{kind}:{n}:{side}", "kind": kind, "network": n, "side": side, "est_s": round(est), "est_peak_gb": round(peak, 1), "mem_gb": int(min(LIMIT, max(5, np.ceil(1.2 * peak + 2))))})
    took, held = CENSUS[n]
    jobs.append({"id": f"neurram:{n}:{m['side']}", "kind": "neurram", "network": n, "side": m["side"], "est_s": round(took + 10), "est_peak_gb": round(held, 1), "mem_gb": int(max(5, np.ceil(1.3 * held + 2)))})
jobs.sort(key=lambda j: -j["est_s"]); (HERE / "jobs.json").write_text(json.dumps(jobs, indent=0))
for k in ("integer", "real"):
    for what, (w, ratio) in zip(("seconds", "GiB"), fit[k]): print(k, what, "per (run, million core inputs, billion cells, thousand soft cores, 100 million weights)", np.round(w, 3), "| estimate over probe", np.round(ratio, 2))
for k in ("integer", "real", "neurram"): print(k, sum(j["kind"] == k for j in jobs), "jobs, plan only", [j["id"] for j in jobs if j["kind"] == k and j.get("plan_only")], round(sum(j["est_s"] for j in jobs if j["kind"] == k) / 3600, 1), "CPU-h, longest", [(j["id"], round(j["est_s"] / 3600, 1), j["mem_gb"]) for j in jobs if j["kind"] == k][:4])
