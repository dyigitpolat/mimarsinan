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

FILES = argv[5].split(",") if len(argv) > 5 else [str(OV / f"out/refined_{A}_K{K}.json")]
def climb(arg):
    B, D, sel, seconds = arg; t0 = __import__("time").time(); n = Net(A); sel = [(tuple(ls), tuple(c)) for ls, c in sel]; best = exact(n, sel, D, B); first = best; tried = 0; go = True; rng = np.random.default_rng(0)
    def ok(ls, c): t = n.tiles(ls, c); return t is not None and t <= NCORE
    def moves(sel, D):
        for j, (ls, c) in enumerate(sel):
            lay = n.group(ls)["layer"]; L = list(dict.fromkeys(lay)); at = {l: [i for i, x in enumerate(lay) if x == l] for l in L if l is not None}; cp = {l: c[v[0]] for l, v in at.items()}
            def put(ch): x = list(c); [x.__setitem__(i, r) for l, r in ch.items() for i in at[l]]; return sel[:j] + [(ls, tuple(x))] + sel[j + 1:], D
            for l in cp:
                for s in (1, -1, 2, -2):
                    if cp[l] + s >= 1: yield put({l: cp[l] + s})
            for a in cp:
                for b in cp:
                    if a != b and cp[a] > 1: yield put({a: cp[a] - 1, b: cp[b] + 1})
            if j + 1 < len(sel):
                (l2, c2) = sel[j + 1]; k = len(n.group((ls[-1],))["cells"]); k2 = len(n.group((l2[0],))["cells"])
                if len(ls) > 1: yield sel[:j] + [(ls[:-1], c[:-k]), (ls[-1:] + l2, c[-k:] + c2)] + sel[j + 2:], D
                if len(l2) > 1: yield sel[:j] + [(ls + l2[:1], c + c2[:k2]), (l2[1:], c2[k2:])] + sel[j + 2:], D
        for d in (D - 1, D + 1, D + 2):
            if d >= 2: yield sel, d
    while go and __import__("time").time() - t0 < seconds:
        go = False; M = list(moves(sel, D)); rng.shuffle(M) if False else None
        for o, d in M:
            if any(not ok(ls, c) for ls, c in o): continue
            tried += 1; t = exact(n, o, d, B)
            if t < best - 1e-5: best, sel, D, go = t, o, d, True; break
            if __import__("time").time() - t0 > seconds: break
        if len(PROF) > 4000: PROF.clear()
    return best, first, B, D, tried, sel
if __name__ == "__main__":
    S = sorted((o for f in FILES for o in json.load(open(f))), key=lambda o: o["time_us"])[:TOP]
    with mp.Pool(min(NW, len(S))) as p: out = sorted(p.imap_unordered(climb, [(o["B"], o["D"], o["sel"], float(__import__("os").environ.get("SECS", 900))) for o in S], chunksize=1), key=lambda r: r[0])
    for o in out: print(A, K, "time", round(o[0], 3), "from", round(o[1], 3), "B", o[2], "D", o[3], "tried", o[4], "groups", [(a[0], a[-1], sum(c)) for a, c in o[5]], flush=True)
    json.dump([dict(time_us=o[0], start_us=o[1], B=o[2], D=o[3], sel=[(list(map(int, a)), [int(z) for z in c]) for a, c in o[5]]) for o in out], open(OV / f"out/refined2_{A}_K{K}.json", "w"))
