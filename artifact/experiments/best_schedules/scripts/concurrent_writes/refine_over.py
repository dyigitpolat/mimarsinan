""
import sys, json, heapq; A, K, NW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); TOP = int(sys.argv[4]) if len(sys.argv) > 4 else 4; argv = sys.argv; sys.argv = ["x", "none", "none", "0"]
exec(open("records/refinement/concurrent_writes/scripts/estimate.py").read().split('if __name__ == "__main__":')[0])

import types; SRC = Path("/work/worktrees/tcad-refine-overlap/src/mimarsinan/mapping/support/overlap"); OVL = types.ModuleType("ovl"); sys.modules["ovl"] = OVL
d = (SRC / "declaration.py").read_text(); d = "from __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import *\nclass OverlapError(ValueError): pass\nTRANSFER_BYTES = 't'\n" + d[d.index("@dataclass(frozen=True)"):d.index("def refuse_overlap(")] + (SRC / "schedule.py").read_text().replace("from __future__ import annotations", "").replace("from mimarsinan.mapping.support.overlap.declaration import OverlapBudget, OverlapError", "")
exec(compile(d, "ovl", "exec"), OVL.__dict__); globals().update({k: v for k, v in OVL.__dict__.items() if not k.startswith("__")})
REST.setdefault(A, json.load(open(OV / "out/rest.json"))[A]); PROF = {}
from mimarsinan.mapping.layout.layout_packer import pack_layout
exec(open("records/refinement/concurrent_writes/scripts/ahead.py").read()); PLAN = plan_ahead if __import__("os").environ.get("AHEAD") else plan_overlap
PACK = {}
def cores_of(n, ls, c):
    ""
    if (ls, c) not in PACK:
        g = n.group(ls); tpl = layout_specs(n.specs, g["tpl"], c); own = [i for i in range(len(c)) for _ in range(c[i])]; q = pack_layout(softcores=tpl, core_types=n.ct, allow_neuron_splitting=True, allow_coalescing=True, collect_placements=True); held, port = {}, {}
        for o, core in q.placements: held.setdefault(int(core), set()).add(own[int(o)]); port[int(core)] = port.get(int(core), 0) + int(tpl[int(o)].operand_axons)
        out = []
        for i, x in enumerate(q.used_core_snapshots):
            left = int(x.used_axons) - port.get(i, 0)
            for m in x.component_axons or (x.axons_per_core,): r = min(int(m), left); left -= r; out.append((tuple(held[i]), r * int(x.used_neurons) / 2))
        PACK[ls, c] = out
    return PACK[ls, c]
def load_of(n, ls, c, D, B):
    k = (ls, c, D, B)
    if k not in PROF:
        q = profile(n, ls, c, D, B)
        PROF[k] = None if q[3] > LIM else Load(tuple(Interval(int(p), int(i), int(o)) for p, i, o in zip(q[4], q[5], q[6])), tuple(Tile(round(z), int(min(q[7][i] for i in ks)), int(max(q[8][i] for i in ks))) for ks, z in cores_of(n, ls, c)))
    return PROF[k]
def exact(n, sel, D, B):
    L = [load_of(n, tuple(ls), tuple(c), D, B) for ls, c in sel]
    if any(x is None for x in L): return 1e9
    R = K // B; b = OverlapBudget(256, 395, R, NCORE, 32, 4, 4, LIM); _c, W = PLAN(L, b); at = {}; time = 0.0
    for w in W:
        if w.beside: at[w.at_load, w.run, w.interval] = at.get((w.at_load, w.run, w.interval), 0) + w.size
        else: time += w.size * WR
    for i, x in enumerate(L):
        s = [p.passes * STEP for p in x.intervals]; time += moved_alone(x.intervals) * TS
        for r in range(R):
            for e, p in enumerate(s): time += max(p, at.get((i, r, e), 0) * WR + moved_beside(x.intervals, R, r, e) * TS) + BAR
    return time / K + REST[A] - BAR / B
def climb(arg):
    B, D, sel = arg; n = Net(A); sel = [(tuple(ls), tuple(c)) for ls, c in sel]; best = exact(n, sel, D, B); first = best; go = True; tried = 0
    cand = {ls: [i for i in np.flatnonzero((r[:, 0] == B) & (r[:, 1] == D) & (r[:, IX["peak1"]] <= LIM))] for ls, (r, _al) in POOL.items()}
    key = {ls: sorted(v, key=lambda i: R1(POOL[ls][0][i], B))[:60] for ls, v in cand.items()}
    while go:
        go = False
        for j in range(len(sel)):
            opts = [sel[:j] + [(sel[j][0], POOL[sel[j][0]][1][i])] + sel[j + 1:] for i in key.get(sel[j][0], [])]
            if j + 1 < len(sel):
                both = sel[j][0] + sel[j + 1][0]
                for h in range(1, len(both)):
                    a, b = both[:h], both[h:]
                    if a in key and b in key and a != sel[j][0]: opts += [sel[:j] + [(a, POOL[a][1][x]), (b, POOL[b][1][y])] + sel[j + 2:] for x in key[a][:8] for y in key[b][:8]]
                if both in key: opts += [sel[:j] + [(both, POOL[both][1][x])] + sel[j + 2:] for x in key[both][:8]]
            for o in opts:
                tried += 1; t = exact(n, o, D, B)
                if t < best - 1e-6: best, sel, go = t, o, True
            if go and j >= len(sel) - 1: break
    return best, first, B, D, tried, sel
def R1(r, B): return (K / B) * r[IX["base1"]] + r[IX["W"]] * WR
if __name__ == "__main__":
    POOL = pickle.load(open(OV / f"out/pool_{A}.pkl", "rb")); WL = Net(A).wl; starts = []
    with mp.Pool(NW) as p: res = [r for r in p.imap_unordered(plan, [(A, B, D, K, "WT") for B in BS for D in DS]) if r]
    res.sort(key=lambda r: r[0]); starts = [(r[1][1], r[1][2], tell(A, r)["sel"]) for r in res[:TOP]]; print([round(r[0], 2) for r in res[:TOP]], flush=True)
    with mp.Pool(min(NW, TOP)) as p: out = sorted(p.imap_unordered(climb, starts, chunksize=1), key=lambda r: r[0])
    for o in out: print(A, K, "time", round(o[0], 3), "from", round(o[1], 3), "B", o[2], "D", o[3], "tried", o[4], "groups", len(o[5]), flush=True)
    json.dump([dict(time_us=o[0], start_us=o[1], B=o[2], D=o[3], sel=[(list(map(int, a)), [int(z) for z in c]) for a, c in o[5]]) for o in out], open(OV / f"out/refined_{A}_K{K}.json", "w"))
