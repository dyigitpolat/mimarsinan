""
import sys, json, pickle, hashlib, numpy as np
from net import *
TC, TS, W0, EW = 8 / 91, 2 / 9 * 1e-3, 1e3 / 2912, .3479e-3; LIM = int(__import__("os").environ.get("BUF_KB", 40)) * 1024; MUS = (0, .3, 3, 1e6); KS = (1, 16, 64, 128, 256); BARS = (22, 100, 465, 2000); WS = (W0, 1.0, 3.0, 10.0, 80.0); jobs = {}
def add(a, side, NC, B, D, sel, n, win, est):
    cop, ends = {}, []
    for ls, c in sel:
        for l, r in zip(n.group(ls)["layer"], c):
            if l is not None: cop[int(l)] = int(r)
    for l in [n.specs[i].perceptron_index for q in n.own for i in n.by[q]]:
        if l is not None: cop.setdefault(int(l), 1)
    k = dict(layer_replication=True, carry_buffer_bytes=LIM, layer_copies=dict(allocation="resident" if side == "once" else "group", copies={str(l): cop[l] for l in sorted(cop)}))
    if side != "once": k["wavefront_group_ends"] = [n.levels.index(ls[-1]) for ls, _c in sel][: len(sel) - (0 if n.own else 1)]
    k["unshared_layers_share_passes"] = True
    if side != "once": k["group_serves_batch"] = True
    if B > 1: k["batch_pipeline_slots"] = B
    if D > 1: k["products_per_barrier"] = D
    if est["passes"] * B > 8192: k["max_schedule_passes"] = 32768 if est["passes"] * B <= 32768 else 131072
    key = json.dumps([a, NC, k], sort_keys=True)
    j = jobs.setdefault(key, dict(id=None, arch=a, N=NC, B=B, D=D, side=side, keys=k, expect=est, wins=[])); j["wins"].append(win)
for f in sys.argv[2].split(","):
    d = pickle.load(open(f, "rb")); a, NC, side, G = d["arch"], d["N"], d["side"], d["groups"]; n = Net(a, cores=NC); wl = n.wl; once = side == "once"; watt = (5 + .05 * NC + .25 + (0 if once else 39)) * 1e-3; arr = {}
    BD = sorted({bd for g in G.values() for bd in g})
    for ls, g in G.items():
        for bd, rows in g.items(): arr[ls, bd] = (np.array([r[:4] for r in rows], float), [r[4] for r in rows])
    for B, D in BD:
        for K in KS:
            if K % B: continue
            load = K
            for b in BARS:
                for w in (WS if not once else (W0,)):
                    if w != W0 and b != 465: continue
                    for mu in MUS:
                        def group(ls):
                            if (ls, (B, D)) not in arr: return None
                            r, cs = arr[ls, (B, D)]; t = (r[:, 0] * TC + r[:, 1] * b * 1e-3) / B; e = r[:, 1] * 1e-3 / B
                            if not once: x = n.group(ls)["out"] + n.group(ls)["into"]; t = t + r[:, 2] / load * max(w, 2 / 9) * 1e-3 + x * TS; e = e + (r[:, 2] / load + x) * EW
                            J = (t + mu * (e + watt * t)) if mu < 1e5 else e + watt * t; i = int(J.argmin()); return J[i], ls, cs[i], r[i]
                        dp = {0: (0.0, ())}
                        for j in range(1, len(wl) + 1):
                            o = [(dp[i][0] + g[0], dp[i][1] + (g[1:],)) for i in range(j) if i in dp and (not once or i == 0 and j == len(wl)) and (g := group(tuple(wl[i:j]))) is not None]
                            if o: dp[j] = min(o, key=lambda v: v[0])
                        if len(wl) not in dp: continue
                        J, sel = dp[len(wl)]
                        if not once and sum(n.tiles(ls, c) for ls, c, _r in sel) + n.own_tiles <= NC: continue
                        P = sum(r[0] for _l, _c, r in sel) + B * len(n.own); E = sum(r[1] for _l, _c, r in sel) + -(-B // D) * len(n.own)
                        add(a, side, NC, B, D, [(ls, c) for ls, c, _r in sel], n, dict(K=K, barrier=b, write=round(w, 3), mu=mu, J=float(J)), dict(passes=P / B, barriers=(E - 1) / B, writes=float(sum(r[2] for _l, _c, r in sel) + n.own_bytes), buffer=max(r[3] for _l, _c, r in sel)))

best = {}
for key, j in jobs.items():
    for w in j["wins"]: best.setdefault((j["arch"], j["N"], j["side"], w["K"], w["barrier"], w["write"], w["mu"], j["B"]), []).append((w["J"], key))
keep = {}
for k, v in best.items():
    v.sort()
    for r, (J, key) in enumerate(v[:3 if k[4] == 465 and k[5] == round(W0, 3) and k[6] < 1 else 1]): keep.setdefault(key, []).append((*k[3:], r))
out = []
for q, (key, w) in enumerate(keep.items()): j = jobs[key]; j["id"] = f"{'m' if j['side'] == 'rewrite' else 's'}_{j['arch']}_N{j['N']}_B{j['B']}_D{j['D']}_{hashlib.sha256(key.encode()).hexdigest()[:8]}"; j["wins"] = j["src"] = w; out.append(j)
json.dump(out, open(sys.argv[1], "w"), indent=0); import collections; print(len(jobs), "plans,", len(out), "to price", collections.Counter((j["arch"], j["side"], j["B"]) for j in out))
