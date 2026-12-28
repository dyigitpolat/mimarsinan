""
import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import *
from fine import FineProblem
from mimarsinan.mapping.support.pipelined_multiplexing import _wavefront
from mimarsinan.search.problems.partition.plan import priced
chip, B = sys.argv[1], int(sys.argv[2]); p = Bench("r18", CHIPS[chip]).problem(B); f = FineProblem(p); plan = priced(f.spans, f.exact.solve([0, -1])[1]); bad = n = 0; t = time.time()
for g in plan.groups:
    unit, whole = f.spans.units[g.unit], p.spans.units[g.unit]
    if unit.wave is None: continue
    w, W = unit.wave, whole.wave; at_key = {}
    for lv in range(g.first, g.end):
        for s in w.count[lv]: at_key.setdefault(w.whole_key[s], []).append(s)
    made, keys, group, reads, levels = {}, [], [], [], []
    for d, level in enumerate(W.levels):
        for i in level:
            for s in at_key.get(W.keys[i], ()): made[(i, s)] = len(keys); keys.append(s); levels.append(d); group.append(None if W.coalescing is None or W.coalescing[i] is None else hash((W.coalescing[i], s[2])))
    for (i, s) in made: reads.append(frozenset(made[(q, r)] for q in W.producers[i] for r in at_key.get(W.keys[q], ()) if (q, r) in made))
    index = {s: unit.wave.count[lv][s] for lv in range(g.first, g.end) for s in w.count[lv]}
    layer_of = {s: layer.index for lv in range(g.first, g.end) for layer in unit.levels[lv] for s in layer.keys}; copies = {s: min(g.copies.get(layer_of[s], 1), index[s]) for s in index}
    got, _ = _wavefront(sorted(range(len(keys)), key=lambda k: (levels[k], k)), keys, reads, 0, group, "a segment", copies, B); q = max(got.values()) + 1; n += 1; bad += q != g.passes
    print(f"slices {g.first} to {g.end}: composed {q}, model {g.passes}", flush=True)
print("groups", n, "that differ", bad, round(time.time() - t), "s")
