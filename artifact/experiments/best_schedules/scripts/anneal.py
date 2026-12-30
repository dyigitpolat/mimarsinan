""
from pick2 import *
S_ = {r["N"]: r for r in json.load(open(sys.argv[1]))["rows"]}; worst = 0.0
for N in map(int, sys.argv[2].split(",")):
    n = net("R18-w100", N)
    for K, m, mu in ((64, "time", 0.0), (64, "energy", 1e6), (1, "time", 0.0)):
        x = S_[N]["K"][str(K)]["ours, no layer stays|ext"][m][0]; B, D = x["B"], x["D"]; tot = [0.0, 0.0]
        for a, b, c in x["groups"]:
            if c is None or not any(q > 1 for q in n.group(a, b)["cap"]): continue
            g = n.group(a, b); cap = g["cap"]; by = g["bytes1"]; once = x["once"]; seen = {}
            def f(c):
                if c not in seen:
                    if n.tiles(a, b, c) > N: seen[c] = None
                    else: p, e, pk = n.run(a, b, c, D, B); seen[c] = value(n, a, b, N, B, K, mu, p, e, float((by * c).sum()), once, D) if pk <= LIM else None
                return seen[c]
            ref = f(tuple(c)); rnd = random.Random(7); cur = tuple([1] * len(cap)); fc = f(cur); best = fc if fc is not None else 1e9; T0 = .1 * ref; it = 0; mx = 20000
            if fc is None: cur = tuple(c); fc = best = ref
            while len(seen) < mx and it < 6 * mx:
                it += 1; T = T0 * (1e-3 ** (it / (6 * mx) if it > mx else len(seen) / mx)); y = list(cur)
                for _ in range(rnd.choice((1, 1, 2, 3, 5))): i = rnd.randrange(len(y)); y[i] = max(1, min(cap[i], y[i] + rnd.choice((-3, -2, -1, 1, 2, 3))))
                y = tuple(y); v = f(y)
                if v is not None and (v <= fc or rnd.random() < np.exp((fc - v) / T)): cur, fc = y, v; best = min(best, v)
            n.rc.clear(); tot[0] += ref; tot[1] += best; worst = max(worst, 1 - best / ref); print(N, K, m, (a, b), "plan", round(ref, 3), "annealing", round(best, 3), "allotments", len(seen), flush=True)
        print("  sum", N, K, m, [round(v, 3) for v in tot], flush=True)
print("largest improvement of a group", worst)
