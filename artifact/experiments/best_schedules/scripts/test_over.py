""
import random
from plib import *
from over import *
import pick2, srch
seed, count, Ns = int(sys.argv[1]), int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]; rnd = random.Random(seed); A = sys.argv[4] if len(sys.argv) > 4 else "R18-w100"; P = PX(A); bad = 0; pick2.LIM = 1 << 20; import over; over.LIM = 1 << 20
for it in range(count):
    N = rnd.choice(Ns); n = Net2(A, N); W[("m", A)] = json.loads((PB_ / f"out/struct/{A}.json").read_text()); W[(A, n.digest)] = n; B, D, K = rnd.choice((1, 2, 4, 8)), rnd.choice((2, 3, 5, 8, 13)), rnd.choice((16, 64)); cut = any(t > N for t in n.level_tiles); opt = rnd.choice(("W",) if cut else ("W", "T", "WT", "WT")); a = 0; G = []
    while a < n.nl:
        if n.level_tiles[a] > N: G.append((a, a + 1, None)); a += 1; continue
        b = a + 1; stop = rnd.random() * .4
        while b < n.nl and n.level_tiles[b] <= N and n.tiles(a, b + 1, None) <= N and rnd.random() > stop: b += 1
        g = n.group(a, b); c = [1] * len(g["cap"])
        for _ in range(rnd.randrange(0, 40)):
            x = rnd.randrange(len(c)); y = list(c); y[x] = min(g["cap"][x], y[x] + rnd.randrange(1, 4))
            if n.tiles(a, b, tuple(y)) <= N: c = y
        G.append((a, b, tuple(c))); a = b
    p = OPlan(n, N, K, B, D, G, opt); k = {**p.keys(), "carry_buffer_bytes": 1 << 20}; r = P.one(k, N, (K,), store="one")
    if r.get("refusal"): print(it, N, B, D, opt, "REFUSED", str(r["refusal"])[:300], flush=True); bad += 1; continue
    q = r["k"][K]; pk = max((prof(n, a, b, c, D, B)[FX["pk0"]] for a, b, c in G if c is not None), default=0)
    if q.get("refusal") or not q.get("time_us"): print(it, N, B, D, opt, "NOT PRICED", str(q.get("refusal") or q.get("refused"))[:400], flush=True); bad += 1; continue
    ok = abs(p.t / q["time_us"] - 1) < 2e-4 and abs(q["passes"] - p.passes) < .01 and abs(q["barriers"] - p.intervals) < .01 and abs(r["peak_B"] - np.ceil(pk)) < 1.01; bad += not ok
    print(it, "N", N, "K", K, "B", B, "D", D, opt, "groups", len(G), "ok" if ok else "DIFFERS", "t", round(p.t, 3), round(q["time_us"], 3), "without", round(p.t0, 2), "e", round(p.e, 2), round(q["energy_uJ"], 2), "peak", pk, r["peak_B"], "kept", p.kept, q["kept_B"], "write", p.w / K, q["write_B"], "wall", r["wall"], flush=True)
    if "T" in opt and ok:
        p1 = int(np.ceil(max(prof(n, a, b, c, D, B)[FX["pk1"]] for a, b, c in G))); v = [P.one({**p.keys(), "carry_buffer_bytes": z}, N, (K,), store="one") for z in (p1, p1 - 1)]; s = [bool(x["k"].get(K, {}).get("time_us")) and not x.get("refusal") for x in v]; bad += s != [True, False]; print("   buffer with transfers beside", p1, "fits", s[0], "one byte less", s[1], str(v[1].get("refusal") or v[1]["k"][K].get("refused") or v[1]["k"][K].get("refusal"))[:200], flush=True)
print("bad", bad, "of", count)
