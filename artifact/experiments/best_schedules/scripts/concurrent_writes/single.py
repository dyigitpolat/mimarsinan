""
import json, sys; sys.path[:0] = ["records/refinement/barrier_elimination/scripts", "records/refinement/concurrent_writes/scripts"]; import model as M; from choose import rule
P, bad, chk = M.load(); D = {"half": ("R18-w050", 242, "none"), "near": ("R18-s64_128_128_256", 242, "none"), "fill": ("R10-s128_224_256_256", 242, "none"), "big": ("R18-w100", 740, "none"), "x07": ("R18-w071", 242, "one"), "x1": ("R18-w100", 242, "one")}; out = {}
for n, (a, N, st) in D.items():
    for K in (1, 16, 64, 128, 256):
        r = [dict(plan=p.id, time_us=p.t0, energy_uJ=p.e0, B=p.B) for p in P if p.arch == a and p.N == N and p.store == st and p.K == K]
        if not r: continue
        c, l = rule(r); out.setdefault(n, {})[K] = dict(chosen=c, least_time=l); print(f"{n:5s} K{K:3d} chosen {c['time_us']:8.3f} {c['energy_uJ']:8.3f} | least time {l['time_us']:8.3f} {l['energy_uJ']:8.3f} | {'same plan' if c['plan'] == l['plan'] else c['plan'] + ' instead of ' + l['plan']}")
json.dump(out, open("records/refinement/concurrent_writes/out/rule_shared.json", "w"), indent=1)
