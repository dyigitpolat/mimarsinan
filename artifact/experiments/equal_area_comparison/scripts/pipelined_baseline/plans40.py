""
import sys, json, pickle
sys.path.insert(0, "records/revision/filling_networks/price/scripts")
from fastplan import *
OUT, NC = sys.argv[1], int(sys.argv[2]); LIMIT = 40960; res = []; BUD = Path("records/revision/replication_pricing/out")
for a in sys.argv[3:]:
    n = Net(a, cores=NC); wl = tuple(l for l in n.levels if all(n.keys[i] is not None for i in n.by[l])); own = [l for l in n.levels if l not in wl]; ot = sum(n.owned((l,))[0] for l in own)
    g = n.group(wl); start = {tuple([1] * len(g["n"]))}
    for b in (1, 4, 16):
        f = B0 / f"out/arch_o13n242_{a}_B{b}.pkl"
        if f.exists():
            for (ls, kind), v in pickle.load(open(f, "rb"))["groups"].items():
                if tuple(ls) == wl:
                    for buf in (32768, None): start |= set((v["arch"].get(buf) or {}))
    if NC != 242:
        for r in json.loads((BUD / "plans_big.json").read_text()):
            if r["arch"] == a and tuple(r["part"][0]) == wl: start.add(tuple(1 if l is None else int(r["copies"].get(str(l), 1)) for l in g["layer"]))
    for B in (1, 2, 4, 8, 16):
        seen = {}
        def score(c):
            if c not in seen:
                T = n.tiles(wl, c)
                if T is None or T + ot > NC: seen[c] = None
                else: P, pk = n.run(wl, c, B); seen[c] = None if pk / 2 > LIMIT else (P / B, pk / 2, T)
            return seen[c]
        near = lambda c: [c[:i] + (c[i] + d,) + c[i + 1:] for i in range(len(c)) if g["layer"][i] is not None for d in (1, -1) if 1 <= c[i] + d <= int(g["n"][i])]
        for c in start: score(c)
        for c in sorted((c for c in seen if seen[c]), key=lambda c: seen[c])[:8]:
            while True:
                best = min((q for q in near(c) if score(q)), key=lambda q: seen[q], default=c)
                if seen[best] < seen[c]: c = best
                else: break
        ok = {c: v for c, v in seen.items() if v}
        if not ok: print(a, NC, B, "no plan"); continue
        c = min(ok, key=lambda c: ok[c]); P, pk, T = ok[c]; cop = {str(int(l)): int(r) for l, r in zip(g["layer"], c) if l is not None}
        for l in [n.specs[i].perceptron_index for q in own for i in n.by[q]]:
            if l is not None: cop.setdefault(str(int(l)), 1)
        k = dict(layer_replication=True, carry_buffer_bytes=LIMIT, layer_copies=dict(allocation="resident", copies=dict(sorted(cop.items(), key=lambda x: int(x[0])))))
        if B > 1: k["batch_pipeline_slots"] = B
        if (P + 2) * B > 8192: k["max_schedule_passes"] = 32768
        res.append(dict(id=f"s_{a}_N{NC}_B{B}", arch=a, N=NC, B=B, side="once", keys=k, src="plans40", expect=dict(P=P + len(own), need=pk, tiles=[T, ot]), variants=[["study", "none"], ["g22", "host"]])); print(a, NC, "B", B, "P", round(P + len(own), 2), "peak", pk, "tiles", T, ot, "copies", list(c), len(seen), flush=True)
json.dump(res, open(OUT, "w"), indent=0)
