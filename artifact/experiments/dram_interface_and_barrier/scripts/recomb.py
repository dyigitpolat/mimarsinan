""
import sys, json, pickle
from pathlib import Path
from mimarsinan.mapping.support.wavefront_groups import level_plan
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
from mimarsinan.mapping.support.resident_copies import _tiles
NC = int(sys.argv[1]); a = "R18-w100"; LIM = 40960; B = 1; A = pickle.load(open(sys.argv[2], "rb")); assert A["N"] == NC; A = A["groups"]
X = dict(tp=.0879120879 + .465, tb=.3434065934e-3, pw=5.2e-3 + NC * 50e-6, ew=.3252e-3, eb=1e-3, ek=.65e-3, ts=1 / 4.5e3, rest=.039, act=.1421); MUS = (0, .03, .1, .3, 1, 3, 10, 1e6)
def te(K, P, W, cross):
    c = 2 * cross; t = P * X["tp"] + W / K * X["tb"] + c * X["ts"]; b = (W / K + c) * X["ts"]
    return t, P * X["eb"] + t * X["pw"] + W / K * X["ew"] + cross * X["ek"] + X["rest"] * max(t - b, 0) + X["act"] * b
d = pickle.load(open(f"records/revision/priced_results/out_rc3/struct/{a}.pkl", "rb")); specs, keys, prod = d["specs"], d["keys"], d["prod"]; ct = [LayoutHardCoreType(256, 64, NC)]
lv = [int(s.latency_tag or 0) for s in specs]; levels = sorted(set(lv)); by = {l: [i for i in range(len(specs)) if lv[i] == l] for l in levels}
wl = [l for l in levels if all(keys[i] is not None for i in by[l])]; own = [l for l in levels if l not in wl]
cells = lambda i: (int(specs[i].input_count) - int(specs[i].operand_axons)) * int(specs[i].output_count)
ow = sum(cells(i) for l in own for i in by[l]) / 2; last = {}; ot = sum(_tiles([specs[i] for i in by[l]], ct, True, True) for l in own)
for i, pr in enumerate(prod):
    for q in pr: last[q] = max(last.get(q, -1), lv[i])
after = lambda lo, hi: sum(int(specs[q].output_count) for q, l in last.items() if lo <= lv[q] <= hi and l > hi) / 2
def layer_of(ls, c={}):
    if ls not in c:
        first = {}
        for l in ls:
            for i in by[l]: first.setdefault(keys[i], i)
        c[ls] = [specs[i].perceptron_index for i in first.values()]
    return c[ls]
parts = {}
for g in [None] + list(range(1, NC)):
    try: q = level_plan(specs, keys, by, levels, lambda _: ct, True, True, g, "")
    except Exception: continue
    if all(w or all(l in own for l in ls) for w, ls in q): parts.setdefault(tuple(tuple(ls) for w, ls in q if w), g)
plans = {}
def add(r, win): plans.setdefault(json.dumps([r["part"], r["copies"], r["mode"], r["G"], r["label"]]), dict(r, wins=[]))["wins"].append(win)
for K in (16, 64):
    for mu in MUS:
        J = lambda P, W, c: (lambda x: x[0] + mu * x[1] if mu < 1e5 else x[1])(te(K, P, W, c)); cache = {}
        def gb(ls, mode="copies"):
            if (ls, mode) in cache: return cache[ls, mode]
            v = A.get((ls, "group")); out = None
            if v is not None:
                c0 = after(ls[0], ls[-1])
                if mode == "fill":
                    fc, (P, pk, W, T) = v["fill"]
                    if T is not None and pk <= LIM: out = (J(P, W, c0), fc, P, W, T, pk, c0)
                else:
                    r = {c: x for buf in (None, 32768, 40960) for c, x in (v["arch"].get(buf) or {}).items() if x[1] <= LIM}
                    if r: c = min(r, key=lambda c: J(r[c][0], r[c][2], c0)); P, pk, W, T = r[c]; out = (J(P, W, c0), c, P, W, T, pk, c0)
            cache[ls, mode] = out; return out
        def emit(q, G, mode, label, sel):
            P, W, cr = sum(s[2] for s in sel) + len(own), sum(s[3] for s in sel) + ow, sum(s[6] for s in sel); t, e = te(K, P, W, cr); T = [s[4] for s in sel] + [ot]
            if sum(T) <= NC: return None
            return (t + mu * e if mu < 1e5 else e), dict(arch=a, side="rewrite", N=NC, B=B, G=G, mode=mode, label=label, part=[list(x) for x in q] + [[l] for l in own], copies={int(l): int(r) for ls, s in zip(q, sel) for l, r in zip(layer_of(ls), s[1]) if l is not None}, P=P, W=W, T=T, buf_need=max(s[5] for s in sel), cross=cr, written=len(sel) + len(own)), (K, mu, t, e)
        cand = []
        for q, G in parts.items():
            for mode in ("copies", "fill"):
                sel = [gb(ls, mode) for ls in q]
                if None not in sel and (r := emit(q, G, mode, "key", sel)): cand.append(r)
        if cand: _, r, w = min(cand, key=lambda r: r[0]); add(r, w)
        m = len(wl); dp = {0: (0.0, ())}
        for j in range(1, m + 1):
            o = [(dp[i][0] + gb(tuple(wl[i:j]))[0], dp[i][1] + (tuple(wl[i:j]),)) for i in range(j) if i in dp and gb(tuple(wl[i:j])) is not None]
            if o: dp[j] = min(o)
        if m in dp and (r := emit(dp[m][1], None, "free", "free", [gb(ls) for ls in dp[m][1]])): add(r[1], r[2])
def keys_of(r):
    k = {"layer_replication": True, "carry_buffer_bytes": LIM}
    if r["mode"] != "fill": k["layer_copies"] = {"allocation": "group", "copies": {str(x): int(b) for x, b in sorted(r["copies"].items())}}
    if r["mode"] == "free": l = [len(x) for x in r["part"]]; k["wavefront_group_ends"] = [sum(l[:i + 1]) - 1 for i in range(len(l) - 1)]
    elif r.get("G"): k["wavefront_group_cores"] = r["G"]
    if r["P"] > 8192: k["max_schedule_passes"] = 32768
    return k
L = list(plans.values()); jobs, seen = [], {}
for r in L:
    k = keys_of(r); q = json.dumps(k, sort_keys=True)
    if q in seen: seen[q]["wins"] += r["wins"]; continue
    j = dict(id=f"n{NC}_{len(jobs)}", arch=a, N=NC, B=1, side="rewrite", keys=k, expect=dict(P=r["P"], written=r["written"], need=r["buf_need"], W=r["W"], cross=r["cross"], T=r["T"]), wins=r["wins"], variants=[["study", "one"]]); seen[q] = j; jobs.append(j)
json.dump(jobs, open(sys.argv[3], "w"), indent=0); print("N", NC, "partitions", len(parts), "plans", len(L), "jobs", len(jobs))
for j in sorted(jobs, key=lambda j: j["expect"]["P"]): e = j["expect"]; print("  ", j["id"], e["P"], "passes", e["written"], "writing", round(e["W"] / 1e6, 2), "MB", e["need"], "B", e["T"], [(w[0], w[1], round(w[2], 1), round(w[3], 1)) for w in j["wins"]][:3])
