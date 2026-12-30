""
import json, sys, importlib.util
from pathlib import Path
F = Path(__file__).resolve().parents[1]
def fr(old):
    sys.argv = ["fronts.py", "x"] + (["--old"] if old else []); s = importlib.util.spec_from_file_location("fr" + str(old), F / "scripts/fronts.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
OLD, NEW = fr(True), fr(False); V = {}
def values(m):
    o = {}
    for K in (64, 16, 1):
        for M, nm in (("R18-w071", "x1/sqrt2"), ("R18-w100", "x1")):
            r = m.best(M, "one", K, "time"); S = {a: m.best(a, "none", K, "time") for a in m.ONE}; A = m.ACC
            def eq(lim):
                c = [p for a, p in S.items() if A[a] >= lim - 1e-9]
                if not c: return None
                q = min(c, key=lambda p: p.t0); return dict(network=m.name(q.arch), accuracy=A[q.arch], time_us=q.t0, energy_uJ=q.e0, time_ratio=r.t0 / q.t0, energy_ratio=r.e0 / q.e0)
            def lead(ax):
                g = lambda p: p.t0 if ax == "time" else p.e0; R = m.best(M, "one", K, ax); c = [p for p in (m.best(a, "none", K, ax) for a in m.ONE) if g(p) <= g(R)]
                if not c: return None
                q = max(c, key=lambda p: (A[p.arch], -g(p))); return dict(at=g(R), single_load=m.name(q.arch), single_load_cost=g(q), single_load_accuracy=A[q.arch], lead_pp=round(A[M] - A[q.arch], 2))
            o[f"{nm}|batch {K}"] = dict(time_us=r.t0, energy_uJ=r.e0, accuracy=A[M], over_fastest_single_load_with_71_4=eq(71.4), over_fastest_single_load_at_least_as_accurate=eq(A[M]), lead_at_equal_time=lead("time"), lead_at_equal_energy=lead("energy"))
    _, e = m.build(); cr = {}
    for k, L in e.items():
        x = L[-1]; d = [z for z in x["multi_minus_single_pp"] if z is not None]; cr[k] = dict(leader_at_the_end=x["leader"], from_=x["from_"], least_lead_pp=min(d), greatest_lead_pp=max(d), intervals=L)
    o["reloading leads from"] = cr; o["best single load"] = max((A_, a) for a, A_ in m.ACC.items() if a in m.ONE); return o
V = dict(old=values(OLD), new=values(NEW)); s0 = json.load(open(F / "seed0.json")); sd = json.load(open(F / "seeds.json")) if (F / "seeds.json").exists() else None
json.dump(dict(protocol=(F / "PROTOCOL.sha256").read_text().split(), amendments=[(F / f"AMENDMENT{i}.sha256").read_text().split("\n") for i in (1, 2)], control=dict(network="R10-s128_224_256_256", seed=0, float_record=3668, float_repeat=3668, float_checkpoint="bit for bit", quantized_record=3577, quantized_repeat=3577), seed0=s0, values=V, seeds_declared=json.load(open(F / "seeds_declared.json")), seeds=sd, five_seed_readings=json.load(open(F / "seedfront.json")), barrier_time=json.load(open(F / "out/barrier.json"))), open(F / "results.json", "w"), indent=1)
for w in ("old", "new"):
    print("=====", w, V[w]["best single load"])
    for k, x in V[w].items():
        if "batch" in k:
            f = lambda q: q and f"{q['network']} {q['accuracy']} {q['time_us']:.2f} us {q['energy_uJ']:.1f} uJ ratio {q['time_ratio']:.2f} {q['energy_ratio']:.2f}"; print(k, f"{x['time_us']:.2f} us {x['energy_uJ']:.1f} uJ {x['accuracy']}", "| 71.4:", f(x["over_fastest_single_load_with_71_4"]), "| strict:", f(x["over_fastest_single_load_at_least_as_accurate"]), "| lead time", x["lead_at_equal_time"] and (x["lead_at_equal_time"]["single_load"], x["lead_at_equal_time"]["lead_pp"]), "energy", x["lead_at_equal_energy"] and (x["lead_at_equal_energy"]["single_load"], x["lead_at_equal_energy"]["lead_pp"]))
    for k, x in V[w]["reloading leads from"].items(): print(k, x["leader_at_the_end"], "from", x["from_"], "least", x["least_lead_pp"], "greatest", x["greatest_lead_pp"])
