""
import sys
from p2 import *
chip, K, NW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); N = CHIPS[chip]; n = bench_net(256); srch.net = pick2.net = lambda a, N_: n; wt = watts(N); BB = [b for b in BS if K % b == 0]; LIM = 1 << 20; STEPS = 64
src = open(PB_ / "scripts/deep.py").read(); exec(src[src.index("def cost("):src.index("def sta(arg)")].replace("def cost(", "def gcost(").replace("q = cost(", "q = gcost("))
def sta(arg):
    B, D = arg; r = [(p.groups, B, D, p.stay, cost(n, p.groups, N, K, B, D, p.stay)[0]) for p in stationary(n, POOL, N, K, B, D, 0.0, steps=STEPS)]; POOL.arr.clear(); return r
t0 = time.time(); POOL = Pool()
for f in sorted(O.glob(f"pool_{chip}_*.pkl")):
    for ab, q in pickle.load(open(f, "rb")).items(): POOL.add(*ab, [(B, D, c, *v) for (B, D), h in q.items() for c, v in h.items()])
old = json.load(open(O / "select.json")); R = []
with mp.Pool(NW) as P:
    for r in P.imap_unordered(sta, [(B, D) for B in BB for D in DS], chunksize=1): R += r
R.sort(key=lambda r: r[4]); seen = {}
for r in R: seen.setdefault((tuple((a, b) for a, b, _c in r[0]), r[1], r[2]), r)
with mp.Pool(NW) as P: C = [x for y in P.imap_unordered(climb, [(r[0], r[1], r[2], 0.0) for r in list(seen.values())[:12]], chunksize=1) for x in y]
best = min([(r[4], r[0], r[1], r[2], r[3]) for r in R[:5]] + [(cost(n, g, N, K, B, D, () if s == "resident" else s)[0], g, B, D, () if s == "resident" else s) for g, B, D, s, _t, _e in C], key=lambda x: x[0])
json.dump(dict(model_us=best[0], groups=best[1], B=best[2], D=best[3], stay=list(best[4])), open(PB_ / f"out/deep/p2_{chip}_{K}.json", "w"), default=float); print(chip, K, "new model time", round(best[0], 3), "B", best[2], "D", best[3], "stay", len(best[4]), "| earlier", {k: round(v, 3) if isinstance(v, float) else None for k, v in old.get(f"{chip}|{K}", {}).items() if "ours_model" in k}, round(time.time() - t0), "s")
