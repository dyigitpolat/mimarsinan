""
import json, glob, hashlib, sys
from pathlib import Path
F = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(F / "scripts")); import shape as S
CH = [x for x in json.load(open(F / "train/choice.json")) if x["set"] != "control"]; OLD = json.load(open("records/refinement/barrier_elimination/out/accuracy.json"))
def res(m, a, s=0):
    p = F / f"train/runs/{m}/s{s}" / (f"F-{a}" if m == "float" else f"Q-{a}-b4444"); f = p / "result.json"
    if not f.exists(): return None
    r = json.loads(f.read_text()); assert r["status"] == "ok" and not r["smoke"] and r["recipe"]["seed"] == s and r["val_total"] == 5000 and r["fillnet"]["data_dir_files"] == ["meta", "train"] and r["fillnet"]["seed"] == s, f; return r
rows = []; ACC = {}
for x in CH:
    a = x["arch"]; f, q = res("float", a), res("teacher", a)
    if q: assert q["total_updates"] == 3000 and f["total_updates"] == 7000 and q["float_checkpoint_sha256"] == hashlib.sha256((F / f"train/runs/float/s0/F-{a}/float_final.pt").read_bytes()).hexdigest() and q["float_val_correct_reeval"] == f["float_val_correct"]; ACC[a] = q["qat_val_correct"] / 50
    rows.append(dict(set=x["set"], arch=a, channels=x["channels"], weights=x["weights"], macs=x["macs"], cores_one_copy=x["cores_one_copy"], estimated_time_us=x["time_us"], float_dev=f and f["float_val_correct"], dev=q and q["qat_val_correct"]))
json.dump(ACC, open(F / "out/accuracy_new.json", "w"), indent=0)
import importlib.util; sys.argv = ["fronts.py", "x"]; _s = importlib.util.spec_from_file_location("fr", F / "scripts/fronts.py"); fr = importlib.util.module_from_spec(_s); _s.loader.exec_module(fr)
def cell(a, st="none"):
    o = {}
    for K in (64, 16, 1):
        for ax in ("time", "energy"):
            c = [p for p in fr.Q if p.arch == a and p.K == K and p.N == 242 and p.store == st]; p = min(c, key=lambda p: (p.t0, p.e0) if ax == "time" else (p.e0, p.t0), default=None)
            if p: o[f"{ax}|{K}"] = dict(plan=p.id, time_us=p.t0, energy_uJ=p.e0, inputs_in_flight=p.B, passes=p.passes, barriers=p.barriers, buffer_B=p.q.get("carry_peak_live_value_bytes"))
    return o
price = {p.arch for p in fr.Q if p.store == "none"}
for r in rows:
    if r["arch"] in price: r["prices"] = cell(r["arch"])
if __name__ == "__main__":
    T = {a: fr.best(a, "none", 64, "time").t0 for a in fr.ONE}; lim = fr.best("R18-w071", "one", 64, "time").t0; lim2 = fr.best("R18-w100", "one", 64, "time").t0; A = {a: round(fr.ACC[a] * 50) for a in T}; SEEDED = {"R10-s128_224_256_256", "R18-w050", "R18-w035", "R10-w050"}
    N1 = min((a for a in T if T[a] <= lim), key=lambda a: (-A[a], T[a])); ok = [a for a in T if A[a] >= 3570]; N2 = min(ok, key=lambda a: T[a]); N3 = min((a for a in T if T[a] <= lim2 and a not in SEEDED and a != N1), key=lambda a: (-A[a], T[a]))
    out = dict(rows=rows, complete=all(r["dev"] for r in rows), time_limit_us=lim, N1=N1, N2=N2, second=N2 if N2 != N1 else N3); json.dump(out, open(F / "seed0.json", "w"), indent=1)
    for r in sorted(rows, key=lambda r: r.get("prices", {}).get("time|64", {}).get("time_us", 0)):
        t = r.get("prices", {}).get("time|64"); print(f"{r['set']:7s} {r['arch']:24s} W {r['weights'] / 1e6:.2f} M {r['macs'] / 1e6:.0f} est {r['estimated_time_us']:.2f}", t and f"time {t['time_us']:.2f} energy {t['energy_uJ']:.1f} B {t['inputs_in_flight']}", "float", r["float_dev"], "dev", r["dev"], r["dev"] and r["dev"] / 50)
    print({k: out[k] for k in ("complete", "N1", "N2", "second")}, "limits", round(lim, 2), round(lim2, 2))
