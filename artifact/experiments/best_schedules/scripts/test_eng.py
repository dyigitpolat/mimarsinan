""
import random
from plib import *
from eng import *
seed, count, Ns = int(sys.argv[1]), int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]; rnd = random.Random(seed); A = sys.argv[4] if len(sys.argv) > 4 else "R18-w100"; P = PX(A); bad = 0
for it in range(count):
    N = rnd.choice(Ns); n = Net2(A, N); B, D = rnd.choice((1, 1, 2, 4, 8)), rnd.choice((1, 2, 3, 5, 8, 13)); a = 0; G = []
    while a < n.nl:
        if n.level_tiles[a] > N: G.append((a, a + 1, None)); a += 1; continue
        b = a + 1; stop = rnd.random() * .5
        while b < n.nl and n.level_tiles[b] <= N and n.tiles(a, b + 1, None) <= N and rnd.random() > stop: b += 1
        g = n.group(a, b); c = [1] * len(g["cap"])
        for _ in range(rnd.randrange(0, 40)):
            x = rnd.randrange(len(c)); y = list(c); y[x] = min(g["cap"][x], y[x] + rnd.randrange(1, 4))
            if n.tiles(a, b, tuple(y)) <= N: c = y
        G.append((a, b, tuple(c))); a = b
    pas = iv = wb = kept = buf = pk = 0; cop = {}
    for a, b, c in G:
        g = n.group(a, b); buf += g["buf"]; into = None
        if c is None: p, e, k, _l, w, into = n.loads(a, N, D, B); c = (1,) * len(g["cap"])
        else: (p, e, k), w = n.run(a, b, c, D, B), float((g["bytes1"] * np.array(c)).sum())
        kept += n.kept(a, b, D, into); pas += p; iv += e; wb += w; pk = max(pk, k)
        for nm, r in zip(g["names"], c):
            if nm is not None: cop[str(nm)] = int(r)
    keys = dict(layer_replication=True, layer_copies=dict(allocation="group", copies=cop), wavefront_group_ends=[b - 1 for _a, b, _c in G[:-1]], unshared_layers_share_passes=True, group_serves_batch=True, max_schedule_passes=131072, carry_buffer_bytes=1 << 20)
    if N < max(n.level_tiles) or n.digest != Net2(A, 740).digest: keys["split_wide_layers"] = True
    if B > 1: keys["batch_pipeline_slots"] = B
    if D > 1: keys["products_per_barrier"] = D
    r = P.one(keys, N, (64,), store="one")
    if r.get("refusal"): print(it, N, B, D, "REFUSED", str(r["refusal"])[:400], flush=True); bad += 1; continue
    q = r["k"][64]; t, e = closed(n, N, 64, B, pas, iv, wb, kept, buf); ok = abs(q["passes"] * B - pas) < .5 and abs(q["barriers"] * B - (iv - 1)) < .5 and abs(q["kept_B"] - kept) < .5 and abs(r["peak_B"] - np.ceil(pk)) < 1.01 and abs(t / q["time_us"] - 1) < 1e-4; bad += not ok
    print(it, "N", N, "B", B, "D", D, "groups", len(G), "ok" if ok else "DIFFERS", "passes", pas, q["passes"] * B, "intervals", iv - 1, q["barriers"] * B, "kept", kept, q["kept_B"], "peak", pk, r["peak_B"], "write", wb / 64, q["write_B"], "onchip", buf, q["onchip_B"], "t", round(t, 3), round(q["time_us"], 3), "e", round(e, 2), round(q["energy_uJ"], 2), "wall", r["wall"], flush=True)
print("bad", bad, "of", count)
