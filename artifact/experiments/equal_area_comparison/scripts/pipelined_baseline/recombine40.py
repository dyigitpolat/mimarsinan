""
import sys, os, json, pickle
from pathlib import Path
from mimarsinan.mapping.support.wavefront_groups import level_plan
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
from mimarsinan.mapping.support.resident_copies import _tiles
OUT = Path("records/revision/priced_results/out_rc3"); A0 = Path("records/revision/replication_pricing/out"); NC = 242

CH = {"one": dict(tp=.0879120879 + .465, tb=.3434065934e-3, pw=5.2e-3 + NC * 50e-6, ew=.3252e-3, eb=1e-3, ek=.65e-3, ts=1 / 4.5e3, rest=.039, act=.1421),
      "eight": dict(tp=.0879120879 + .465, tb=.3434065934e-3, pw=5.2e-3 + NC * 50e-6, ew=.3252e-3, eb=1e-3, ek=.65e-3, ts=1 / 36e3, rest=.312, act=.9562),
      "g22": dict(tp=1.465, tb=.08, pw=5e-3 + NC * 50e-6, ew=.1604e-3, eb=1e-3, ek=.32e-3, ts=1 / 4.5e3, rest=.039, act=.1421)}
MUS = (0, .03, .1, .3, 1, 3, 10, 1e6)
def te(ch, K, P, W, cross):
    x = CH[ch]; c = 2 * cross; t = P * x["tp"] + W / K * x["tb"] + c * x["ts"]; b = (W / K + c) * x["ts"]
    return t, P * x["eb"] + t * x["pw"] + W / K * x["ew"] + cross * x["ek"] + x["rest"] * max(t - b, 0) + x["act"] * b
plans = {}; LIM = 40960
def add(r, win):
    k = json.dumps([r["arch"], r["B"], r["part"], r["copies"], r["mode"], r["G"], r["label"]])
    plans.setdefault(k, dict(r, wins=[]))["wins"].append(win)
for a in sys.argv[2:]:
    d = pickle.load(open(OUT / f"struct/{a}.pkl", "rb")); specs, keys, prod = d["specs"], d["keys"], d["prod"]; ct = [LayoutHardCoreType(256, 64, NC)]
    lv = [int(s.latency_tag or 0) for s in specs]; levels = sorted(set(lv)); by = {l: [i for i in range(len(specs)) if lv[i] == l] for l in levels}
    wl = [l for l in levels if all(keys[i] is not None for i in by[l])]; own = [l for l in levels if l not in wl]
    cells = lambda i: (int(specs[i].input_count) - int(specs[i].operand_axons)) * int(specs[i].output_count)
    ow = sum(cells(i) for l in own for i in by[l]) / 2; last = {}; ot = sum(_tiles([specs[i] for i in by[l]], ct, True, True) for l in own)
    for i, pr in enumerate(prod):
        for q in pr: last[q] = max(last.get(q, -1), lv[i])
    after = lambda lo, hi: sum(int(specs[q].output_count) for q, l in last.items() if lo <= lv[q] <= hi and l > hi) / 2
    layers = {}
    def layer_of(ls):
        if ls not in layers:
            m = [i for l in ls for i in by[l]]; first = {}
            for i in m: first.setdefault(keys[i], i)
            layers[ls] = [specs[i].perceptron_index for i in first.values()]
        return layers[ls]
    parts = {}
    for g in [None] + list(range(1, NC)):
        try: q = level_plan(specs, keys, by, levels, lambda _: ct, True, True, g, "")
        except Exception: continue
        if all(w or all(l in own for l in ls) for w, ls in q): parts.setdefault(tuple(tuple(ls) for w, ls in q if w), g)
    for B in (1, 4, 16):
        f = A0 / f"arch_m_{a}_B{B}.pkl"
        if not f.exists(): continue
        A = pickle.load(open(f, "rb"))["groups"]
        for ch in (("one", "eight", "g22") if B == 1 else ("one", "eight")):
            for K in (1, 16, 64):
                if K % B: continue
                rw = K / B if B > 1 else 1
                for mu in MUS:
                    J = lambda P, W, c: (lambda x: x[0] + mu * x[1] if mu < 1e5 else x[1])(te(ch, K, P, W * rw, c)); cache = {}
                    def gb(ls, mode="copies"):
                        if (ls, mode) in cache: return cache[ls, mode]
                        v = A.get((ls, "group")); out = None
                        if v is not None:
                            c0 = after(ls[0], ls[-1])
                            if mode == "fill":
                                fc, (P, pk, W, T) = v["fill"]
                                if T is not None and pk <= LIM: out = (J(P, W, c0), fc, P, W, T, pk, c0)
                            elif v["arch"][32768]:
                                r = {**{c: x for c, x in (v["arch"].get(None) or {}).items() if x[1] <= LIM}, **v["arch"][32768]}; c = min(r, key=lambda c: J(r[c][0], r[c][2], c0)); P, pk, W, T = r[c]; out = (J(P, W, c0), c, P, W, T, pk, c0)
                        cache[ls, mode] = out; return out
                    def emit(q, G, mode, label, sel):
                        P, W, cr = sum(s[2] for s in sel) + len(own), sum(s[3] for s in sel) + ow, sum(s[6] for s in sel); t, e = te(ch, K, P, W * rw, cr); T = [s[4] for s in sel] + [ot]
                        if sum(T) <= NC: return None
                        cop = {int(l): int(r) for ls, s in zip(q, sel) for l, r in zip(layer_of(ls), s[1]) if l is not None}
                        return (t + mu * e if mu < 1e5 else e), dict(arch=a, side="rewrite", N=NC, B=B, G=G, mode=mode, label=label, part=[list(x) for x in q] + [[l] for l in own], copies=cop, P=P, W=W, T=T, buf_need=max(s[5] for s in sel), cross=cr, written=len(sel) + len(own)), (ch, K, mu, t, e)
                    cand = []
                    for q, G in parts.items():
                        for mode in ("copies", "fill"):
                            sel = [gb(ls, mode) for ls in q]
                            if None in sel: continue
                            r = emit(q, G, mode, "key", sel)
                            if r: cand.append(r)
                    if cand: _, r, w = min(cand, key=lambda r: r[0]); add(r, w)
                    if ch == "g22" and mu not in (0, 1e6): continue
                    m = len(wl); dp = {0: (0.0, ())}
                    for j in range(1, m + 1):
                        o = [(dp[i][0] + gb(tuple(wl[i:j]))[0], dp[i][1] + (tuple(wl[i:j]),)) for i in range(j) if i in dp and gb(tuple(wl[i:j])) is not None]
                        if o: dp[j] = min(o)
                    if m in dp:
                        r = emit(dp[m][1], None, "free", "free", [gb(ls) for ls in dp[m][1]])
                        if r: add(r[1], r[2])
    print(a, "partitions", len(parts), "plans so far", len(plans), flush=True)
json.dump(list(plans.values()), open(sys.argv[1], "w"), indent=0)
