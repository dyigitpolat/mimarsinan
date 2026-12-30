""
import sys; from t6lib import *
KS6 = (1, 4, 16, 64, 256)
if sys.argv[1] == "jobs":
    J = {}
    for a, side in SIX:
        for K in KS6:
            if side == "single": R = [row(p) for p in plans(a, side, 64) + plans(a, side, 16) + plans(a, side, 1) if K % p.B == 0]
            else: R = allp(a, side, K)
            if R:
                c, l = rule(R)
                near = sorted(R, key=lambda r: r["time_us"])[:3]
                for r in [c, l] + near: j = mk(r["plan"], a, side, KS6, [N0]); J[j["id"]] = j
        if side == "reload":
            for x in json.load(open(T6 / f"K4/jobs_{a}_N242.json")): JOBS[x["id"]] = x; j = mk(x["id"], a, side, KS6, [N0]); J[j["id"]] = j
    J = list(J.values()); json.dump(J, open(T6 / "jobs_a.json", "w")); chunks(J, T6 / "chunks_a", 3); print(len(J))
else:
    P = read(T6 / "price_a"); O = {}
    for a, side in SIX:
        for K in KS6:
            R = [r for r in P[a, "once" if side == "single" else "rewrite"] if r["K"] == K]; c, l = rule(R); O.setdefault(a, dict(name=name(a), side=side, batches={}))["batches"][str(K)] = dict(chosen={k: c[k] for k in ("plan", "time_us", "energy_uJ", "B", "loads")}, least_time={k: l[k] for k in ("plan", "time_us", "energy_uJ", "B", "loads")}, plans=len(R)); print(f"{name(a):34s} batch {K:3d} {c['time_us']:9.2f} us {c['energy_uJ']:9.2f} uJ  least {l['time_us']:9.2f} {l['energy_uJ']:9.2f} B {c['B']} {len(R)} plans")
    json.dump(O, open(T6 / "a.json", "w"), indent=1)
