""
import sys, json, hashlib; from robust import *
from net import Net
O = json.load(open(F / "out/reopt.json")); R = json.load(open(F / "out/robust_reopt.json")); fx = {s: {a: best(a, s) for a in members(s)} for s in SIDE}; J, W = {}, []
def keys(a, side, r):
    n = Net(a); k = dict(layer_replication=True, carry_buffer_bytes=40960, unshared_layers_share_passes=True, max_schedule_passes=131072); B, D = r[1], r[2]; cop, ends = {}, []
    for i, j, c in ([(0, len(n.wl), r[3])] if side == "single" else r[3]):
        ls = n.wl[i:j]; ends.append(n.levels.index(ls[-1]))
        for l, x in zip(n.group(ls)["layer"], c):
            if l is not None: cop[int(l)] = int(x)
    k["layer_copies"] = dict(allocation="resident" if side == "single" else "group", copies={str(l): cop[l] for l in sorted(cop)})
    if side == "reload": k["group_serves_batch"] = True; k["wavefront_group_ends"] = ends[:-1]
    if B > 1: k["batch_pipeline_slots"] = B
    if D > 1: k["products_per_barrier"] = D
    return k
old = {j["id"]: j for f in list((SHD / "out/b40").glob("j_*.json")) + list((F / "out/b40").glob("j_*.json")) for j in json.load(open(f))}
for (b, f, s, w), rows in zip(POINTS, R.values()):
    for d in rows:
        for side, a in {("reload", d["reload_arch"]), ("single", d.get("opponent_arch")), ("single", SP[RP.index(d["reload_arch"])])}:
            if not a: continue
            r = O.get(f"{side}|{a}", {}).get(f"{b}|{f}"); t0 = at(fx[side][a], s, b, w); fixed = r is None or r[0] >= t0; k = dict(old[fx[side][a].id]["keys"], max_schedule_passes=131072) if fixed else keys(a, side, r); h = json.dumps([a, k], sort_keys=True); i = f"{side}_{a}_{hashlib.sha256(h.encode()).hexdigest()[:8]}"
            j = J.setdefault(i, dict(id=i, arch=a, side="once" if side == "single" else "rewrite", keys=k, B=k.get("batch_pipeline_slots", 1), points=[], ks=[64], N=242)); p = [s, b, w]
            if p not in j["points"]: j["points"].append(p)
            W.append((i, b, f, p, min(t0, r[0] if r else 9e9)))
if sys.argv[1] == "jobs": json.dump(list(J.values()), open(sys.argv[2], "w"), indent=0); print(len(J), "plans", sum(len(j["points"]) for j in J.values()), "prices")
else:
    e = []; miss = 0
    for i, b, f, p, t in W:
        q = Path(sys.argv[2]) / f"{i}.json"
        if not q.exists(): miss += 1; continue
        q = json.loads(q.read_text()); c = [v for k, v in q.get("k", {}).items() if [float(x) for x in k.split("|")[1].split("@")[1:]] == [float(x) for x in map(str, p)]]
        if not c or not c[0].get("t_us"): print("no price", i, b, f, q.get("error") or q.get("refusal")); continue
        e.append((c[0]["t_us"][1] / t - 1, i, b, f))
    print(len(e), "prices, missing", miss, "difference to the estimate: min %.2g max %.2g" % (min(e)[0], max(e)[0])); print([x for x in e if abs(x[0]) > 1e-3][:6])
