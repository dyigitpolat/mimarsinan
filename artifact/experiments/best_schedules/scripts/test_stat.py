""
import random
from plib import *
from eng import *
seed, count, Ns = int(sys.argv[1]), int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]; rnd = random.Random(seed); A = "R18-w100"; P = PX(A); bad = 0
for it in range(count):
    N = rnd.choice(Ns); n = Net2(A, N); B, D = rnd.choice((1, 1, 2, 4)), rnd.choice((1, 2, 5, 8, 13)); names = [(l, x, nm) for l in range(n.nl) for x, nm in enumerate(n.group(l, l + 1)["names"]) if nm is not None]
    keep, S = set(), 0; lev = {}
    for _ in range(rnd.randrange(1, 6)):
        l, x, nm = rnd.choice(names); t = n.layer_tiles(l, l + 1, x, 1)
        if nm not in keep and S + t <= N - 160: keep.add(nm); S += t; lev[l] = lev.get(l, 0) + t
    free = N - S; a = 0; G = []; fits = lambda a, b, c: n.tiles(a, b, c) <= free + sum(lev.get(l, 0) for l in range(a, b))
    while a < n.nl:
        b = a + 1; stop = rnd.random() * .3
        while b < n.nl and fits(a, b + 1, None) and rnd.random() > stop: b += 1
        g = n.group(a, b); c = [1] * len(g["cap"])
        for _ in range(rnd.randrange(0, 30)):
            x = rnd.randrange(len(c)); y = list(c)
            if g["names"][x] in keep: continue
            y[x] = min(g["cap"][x], y[x] + rnd.randrange(1, 4))
            if fits(a, b, tuple(y)): c = y
        G.append((a, b, tuple(c))); a = b
    pas = iv = wb = kept = buf = pk = 0; cop = {}
    for a, b, c in G:
        g = n.group(a, b); buf += g["buf"]; kept += n.kept(a, b, D); (p, e, k) = n.run(a, b, c, D, B); wb += sum(float(bb) * r for bb, r, nm in zip(g["bytes1"], c, g["names"]) if nm not in keep); pas += p; iv += e; pk = max(pk, k)
        for nm, r in zip(g["names"], c):
            if nm is not None: cop[str(nm)] = int(r)
    keys = dict(layer_replication=True, layer_copies=dict(allocation="group", copies=cop, stationary=sorted(keep)), wavefront_group_ends=[b - 1 for _a, b, _c in G[:-1]], unshared_layers_share_passes=True, group_serves_batch=True, max_schedule_passes=131072, carry_buffer_bytes=1 << 20)
    if B > 1: keys["batch_pipeline_slots"] = B
    if D > 1: keys["products_per_barrier"] = D
    r = P.one(keys, N, (64,), store="one")
    if r.get("refusal"): print(it, N, B, D, sorted(keep), "groups", [(a, b) for a, b, _ in G], "REFUSED", str(r["refusal"])[:500], flush=True); bad += 1; continue
    q = r["k"][64]; t, e = closed(n, N, 64, B, pas, iv, wb, kept, buf); ok = abs(q["passes"] * B - pas) < .5 and abs(q["barriers"] * B - (iv - 1)) < .5 and abs(q["kept_B"] - kept) < .5 and abs(r["peak_B"] - np.ceil(pk)) < 1.01 and abs(t / q["time_us"] - 1) < 1e-4; bad += not ok
    print(it, "N", N, "B", B, "D", D, "stationary", sorted(keep), S, "groups", len(G), "ok" if ok else "DIFFERS", "passes", pas, q["passes"] * B, "intervals", iv - 1, q["barriers"] * B, "kept", kept, q["kept_B"], "peak", pk, r["peak_B"], "write", wb / 64, q["write_B"], "t", round(t, 3), round(q["time_us"], 3), "e", round(e, 2), round(q["energy_uJ"], 2), "writing", q["writing"], flush=True)
print("bad", bad, "of", count)
