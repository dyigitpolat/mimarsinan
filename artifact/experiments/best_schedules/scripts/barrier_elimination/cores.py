""
import json, sys; sys.path.insert(0, "records/refinement/barrier_elimination/scripts"); import model as M
P, _, _ = M.load(); T = json.load(open(M.SH + "/table.json"))["designs"]; AREA = {242: 33.3, 204: 28.1, 190: 26.2, 169: 23.4, 160: 22.1}; O = {}
for a, st, Ns in (("R18-w100", "one", (242, 204, 190, 169, 160)), ("R18-w071", "one", (242, 169)), ("R18-w100", "none", (740,))):
    for N in Ns:
        for K in (64, 16):
            c = [p for p in P if p.arch == a and p.N == N and p.store == st and p.K == K]
            if not c: continue
            p = min(c, key=lambda p: (p.t0, p.e0)); f, n = T["fill"]["batches"][str(K)], T["near"]["batches"][str(K)]; O[f"{a}|{N}|batch {K}"] = dict(plan=p.id, core_area_mm2=AREA.get(N), time_us=p.t0, energy_uJ=p.e0, passes=p.passes, barriers=p.barriers, writing=p.written, inputs=p.B, to_ResNet10=[p.t0 / f["time_us"], p.e0 / f["energy_uJ"]], to_near=[p.t0 / n["time_us"], p.e0 / n["energy_uJ"]]); print(a, N, K, {k: (round(v, 2) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in list(O.values())[-1].items()})
json.dump(O, open(M.SH + "/cores.json", "w"), indent=1)
