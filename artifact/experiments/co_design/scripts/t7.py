""
import json, sys, math, random, bisect
from pathlib import Path
HL = Path("records/06_build/headline_v46")
HR = json.loads((HL / "headline_rules.json").read_text()); HC = json.loads((HL / "headline_result.json").read_text())["measured_table"]["correct"]; EPS = 1e-9
rows = json.loads(Path(sys.argv[1]).read_text()); DEVS = [int(x) for x in (sys.argv[sys.argv.index("--devices") + 1] if "--devices" in sys.argv else "0,1,8").split(",")]
AR = {a["id"]: a for a in HR["architectures"]}
def macs_act(a):
    m = x = 0
    for u in AR[a]["units"]:
        i, o, k = u["cin"], u["cout"], u["k"]; s = 1 if u["name"] == "fc" else 32 // 2 ** u["stage"]
        m += i * o * k * k * s * s; x += o * s * s
    return m, x
NETS = []
for n, r in enumerate(HR["members"]):
    a = r["arch"]; sp = [AR[a]["census_stage_params"][str(i)] for i in (1, 2, 3, 4)]; mac, act = macs_act(a)
    NETS.append(dict(label=r["label"], arch=a, order=n, count=HC[r["label"]], size=r["census_params"], bits=sum(p * b for p, b in zip(sp, r["bits"])), mac=mac, act=act, four=set(r["bits"]) == {4}))
assert [m["mac"] for m in NETS if m["label"] == "R18 w1/2 b4444"] == [139322368]
CELLS = {"batch 64": (64, 33.264), "batch 16": (16, 33.264), "batch 1, loose": (1, 33.264), "batch 1, tight": (1, 16.632)}
ENDS = ("low", "nominal", "high"); NF = {"NF-bits": "bits", "NF-size": "size", "NF-MAC": "mac", "NF-act": "act"}
def table(K, cap, dev, metric, end):
    ""
    o = {}; key = f"{metric[0]}{dev}"
    for r in rows:
        if r["K"] == K and r["area"] <= cap * (1 + EPS): o.setdefault(r["arch"], []).append((r[key][end], r["chip"], r["cores"], r["arm"], r["area"]))
    return o
def step(points, targets):
    ""
    pts = sorted(points, key=lambda p: -p[0]); out = []; i = 0; best = math.inf
    for t in sorted(targets, reverse=True):
        while i < len(pts) and pts[i][0] >= t: best = min(best, pts[i][1]); i += 1
        out.append(best)
    return out[::-1]
def compare(C, J):
    r = [c / j for c, j in zip(C, J) if c < math.inf]; ab = [i for i, (c, j) in enumerate(zip(C, J)) if c < math.inf and c > j * (1 + EPS)]
    s = sorted(r); return dict(targets=len(J), defined=len(r), above=len(ab), worst_extra=(max(r) - 1) if r else None, median_extra=(s[(len(s) - 1) // 2] - 1) if s else None, above_index=[ab[0], ab[-1]] if ab else None, extra_where_above=[min(C[i] / J[i] for i in ab) - 1, max(C[i] / J[i] for i in ab) - 1] if ab else None)
def cell(nets, K, cap, dev, metric, end, chip_rules=True):
    T = table(K, cap, dev, metric, end); N = [m for m in nets if m["arch"] in T]
    if not N: return None
    cost = {a: min(v)[0] for a, v in T.items()}; mn = min(cost[m["arch"]] for m in N); tw = max(m["count"] for m in N if cost[m["arch"]] <= mn * (1 + EPS)); hi = max(m["count"] for m in N); G = list(range(tw, hi + 1))
    J = step([(m["count"], cost[m["arch"]]) for m in N], G); out = dict(targets=len(G), window=[tw, hi], networks=len(N), rules={}); lo_all = min(m["count"] for m in N)
    for name, k in NF.items():
        order = sorted(N, key=lambda m: (m[k], m["bits"] if k != "bits" else m["size"], -m["count"], m["order"])); picks = {}
        def pick(t): return next(m for m in order if m["count"] >= t)
        allp = {m["label"]: m for m in N if pick(m["count"])["label"] == m["label"]}
        at = [cost[pick(t)["arch"]] for t in G]; out["rules"][name] = dict(pooled=compare(step([(m["count"], cost[m["arch"]]) for m in allp.values()], G), J), pick=compare(at, J), networks=len(allp))
        for w in ("pooled", "pick"):
            q = out["rules"][name][w]
            if q["above_index"]: q["above_accuracy"] = [G[q["above_index"][0]] / 50, G[q["above_index"][1]] / 50]
        if name == "NF-bits":
            bad = {}
            for t, c, j in zip(G, at, J):
                if c > j * (1 + EPS): b = min((m for m in N if m["count"] >= t), key=lambda m: cost[m["arch"]]); e = bad.setdefault((pick(t)["label"], b["label"]), [t, t, c / j - 1]); e[1] = t
            out["rules"][name]["where_the_pick_loses"] = [dict(pick=a, codesign=b, accuracy=[x[0] / 50, x[1] / 50], targets=x[1] - x[0] + 1, extra=x[2]) for (a, b), x in bad.items()]
    if chip_rules:
        chips = {}; alld = [(d, m) for m in N for d in T[m["arch"]]]; tie = lambda d: (d[0], d[4], d[2], d[1])
        for c, n in (("study_compass", "CF-fill(COMPASS)"), ("study_isaac_like", "CF-fill(ISAAC-like)")):
            cs = [d[2] for v in T.values() for d in v if d[1] == c]
            if cs: chips[n] = (c, max(cs))
        for n, a in (("CF-ref", "R18-w100"), ("CF-ref(R10)", "R10-w100"), ("CF-ref(R34)", "R34-w100")):
            v = [d for d in T.get(a, []) if d[1] == "study_compass"]
            if v: chips[n] = min(v, key=tie)[1:3]
        if "R18-w100" in T: chips["CF-ref-all"] = min(T["R18-w100"], key=tie)[1:3]
        big = max(N, key=lambda m: (m["size"], m["bits"], -m["order"])); chips["CF-LW"] = min(T[big["arch"]], key=tie)[1:3]
        for n, (c, k) in chips.items():
            pts = [(m["count"], min((d[0] for d in T[m["arch"]] if d[1] == c and d[2] == k), default=math.inf)) for m in N]
            out["rules"][n] = dict(pooled=compare(step(pts, G), J), chip=[c, k])
    return out
def main():
    out = dict(cells={}, heldout={}, networks=len(NETS), note="energy and time per inference with the host's work and link; devices: DRAM devices of a chip that rewrites its weights (0: before the DRAM idle term)")
    for dev in DEVS:
        for c, (K, cap) in CELLS.items():
            for metric in ("energy", "time"):
                for e, end in enumerate(ENDS): out["cells"][f"{dev} devices|{c}|{metric}|{end}"] = cell(NETS, K, cap, dev, metric, e)
    PARTS = {"4-bit networks": lambda m: m["four"], "networks with fewer than 4 bits somewhere": lambda m: not m["four"], "without ResNet-10": lambda m: m["arch"][:3] != "R10", "without ResNet-18": lambda m: m["arch"][:3] != "R18", "without ResNet-34": lambda m: m["arch"][:3] != "R34",
             "ResNet-10 only": lambda m: m["arch"][:3] == "R10", "ResNet-18 only": lambda m: m["arch"][:3] == "R18", "ResNet-34 only": lambda m: m["arch"][:3] == "R34", "width 1 only": lambda m: "w100" in m["arch"], "width 1/sqrt2 only": lambda m: "w071" in m["arch"], "width 1/2 only": lambda m: "w050" in m["arch"]}
    rnd = random.Random(20261228); HALVES = [set(rnd.sample(range(len(NETS)), len(NETS) // 2)) for _ in range(500)]
    for dev in DEVS:
        for c, (K, cap) in CELLS.items():
            for metric in ("energy", "time"):
                for e in (1, 2):
                    T = table(K, cap, dev, metric, e); cost = {a: min(v)[0] for a, v in T.items()}
                    def quick(nets, how):
                        N = [m for m in nets if m["arch"] in cost]
                        if not N: return None
                        mn = min(cost[m["arch"]] for m in N); tw = max(m["count"] for m in N if cost[m["arch"]] <= mn * (1 + EPS)); hi = max(m["count"] for m in N); order = sorted(N, key=lambda m: (m["bits"], m["size"], -m["count"], m["order"])); best = 0; first = []; m0 = -1
                        for m in order:
                            if m["count"] > m0: first.append(m); m0 = m["count"]
                        cs = [m["count"] for m in first]; above = n = 0; Jc = sorted(((m["count"], cost[m["arch"]]) for m in N)); suf = []; b = math.inf
                        for x in reversed(Jc): b = min(b, x[1]); suf.append((x[0], b))
                        suf = suf[::-1]; jk = [x[0] for x in suf]
                        if how == "pooled":
                            q = []; b = math.inf
                            for m in reversed(first): b = min(b, cost[m["arch"]]); q.append(b)
                            q = q[::-1]
                        for t in range(tw, hi + 1):
                            i = bisect.bisect_left(cs, t); c_ = q[i] if how == "pooled" else cost[first[i]["arch"]]; j = suf[bisect.bisect_left(jk, t)][1]; n += 1
                            if c_ > j * (1 + EPS): above += 1; best = max(best, c_ / j - 1)
                        return above, n, best
                    key = f"{dev} devices|{c}|{metric}|{ENDS[e]}"; o = out["heldout"][key] = {}
                    for how in ("pooled", "pick"):
                        o[how] = {n: (lambda r: r and dict(above=r[0], targets=r[1], worst_extra=r[2]))(quick([m for m in NETS if f(m)], how)) for n, f in PARTS.items()}
                        r = [x for x in (quick([m for i, m in enumerate(NETS) if i in h], how) for h in HALVES) if x]; w = sorted(x[2] for x in r)
                        o[how]["random halves of the pool"] = dict(draws=len(r), draws_with_a_loss=sum(x[0] > 0 for x in r), share_of_targets_above=sum(x[0] for x in r) / sum(x[1] for x in r), worst_extra_median=w[len(w) // 2], worst_extra_95=w[int(.95 * len(w))], worst_extra_max=w[-1])
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); return out
if __name__ == "__main__":
    o = main()
    for k, v in o["cells"].items():
        if v is None: continue
        b, s = v["rules"]["NF-bits"], v["rules"]["NF-size"]; f = lambda q: f"{q['above']}/{q['targets']} worst +{100 * q['worst_extra']:.1f}%" + (f" at {q['above_accuracy']}" if q.get("above_accuracy") else "")
        print(f"{k:42s} pooled bits {f(b['pooled'])} | size {f(s['pooled'])} || pick bits {f(b['pick'])} | size {f(s['pick'])}")
