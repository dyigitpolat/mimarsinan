""
import json, sys, numpy as np, time, hashlib; sys.path.insert(0, "records/refinement/barrier_elimination/scripts"); import model as M
SH, B0, W0, TS, ES = M.SH, M.B0, M.W0, M.TS, M.ES; P, bad, chk = M.load(); T = json.load(open(SH + "/table.json"))["designs"]; ACC = json.load(open(SH + "/out/accuracy.json")); COMMIT = json.load(open(SH + "/table.json"))["tree"]
OLD = json.load(open("artifact/figures/data/fig_samearea.json")); WX = {"w025": "x1/4", "w035": "x1/(2 sqrt2)", "w050": "x1/2", "w071": "x1/sqrt2", "w100": "x1", "k097": "x97/128", "k044": "x44/128"}
name = lambda a: {"R10": "ResNet-10", "R18": "ResNet-18", "R34": "ResNet-34"}[a[:3]] + " " + (WX[a[4:]] if a[4:] in WX else "(" + ", ".join(a[5:].split("_")) + ")"); f4 = lambda x: float(f"{x:.4g}"); P2 = [p for p in P if p.N == 242]; ONE = {p.arch for p in P2 if p.store == "none"}; MUL = {p.arch for p in P2 if p.store == "one"}
def best(a, st, K, ax):
    c = [p for p in P2 if p.arch == a and p.store == st and p.K == K]; return min(c, key=lambda p: (p.t0, p.e0) if ax == "time" else (p.e0, p.t0), default=None)
def side(st, K, ax):
    B = sorted((q for q in (best(a, st, K, ax) for a in (ONE if st == "none" else MUL)) if q), key=lambda p: (p.t0 if ax == "time" else p.e0, -ACC[p.arch])); front, top = [], -1
    for p in B:
        if ACC[p.arch] > top: front.append(p); top = ACC[p.arch]
    return front, B
rows = lambda L, ax: dict(x=[f4(p.t0 if ax == "time" else p.e0) for p in L], y=[ACC[p.arch] for p in L], network=[name(p.arch) for p in L], inputs_in_flight=[p.B for p in L], plan=[p.id for p in L]); pan, eq = {}, {}
for ax in ("time", "energy"):
    pan[ax] = dict(single={}, single_members={}, multi={}, multi_members={}, source=f"barrier_elimination/out/b40/price, branch tcad-refine {COMMIT[:10]}")
    for K in (64, 16, 1):
        for st, n in (("none", "single"), ("one", "multi")): f, m = side(st, K, ax); pan[ax][n][str(K)], pan[ax][n + "_members"][str(K)] = rows(f, ax), rows(m, ax)
        ev = sorted([(x, "single", y) for x, y in zip(pan[ax]["single"][str(K)]["x"], pan[ax]["single"][str(K)]["y"])] + [(x, "multi", y) for x, y in zip(pan[ax]["multi"][str(K)]["x"], pan[ax]["multi"][str(K)]["y"])]); s = m_ = None; out = []
        for x, w, y in ev:
            if w == "single": s = y
            else: m_ = y
            lead = "single" if m_ is None else "multi" if s is None else "equal" if m_ == s else "multi" if m_ > s else "single"; d = None if None in (s, m_) else round(m_ - s, 2)
            if out and out[-1]["leader"] == lead: out[-1]["multi_minus_single_pp"].append(d)
            else:
                if out: out[-1]["to"] = x
                out.append(dict(leader=lead, from_=x, to=None, multi_minus_single_pp=[d]))
        eq[f"batch {K} | {ax}"] = out
mk = {K: {n: dict(name=T[n]["name"].split(",")[0] if n != "fill" else "ResNet-10 (128, 224, 256, 256)", acc=ACC[{"fill": "R10-s128_224_256_256", "near": "R18-s64_128_128_256", "half": "R18-w050", "x07": "R18-w071", "x1": "R18-w100"}[n]], time=f4(T[n]["batches"][K]["time_us"]), energy=f4(T[n]["batches"][K]["energy_uJ"]), inputs_in_flight=T[n]["batches"][K]["inputs_in_flight"], products_per_barrier=T[n]["batches"][K]["products_per_barrier"]) for n in ("fill", "near", "half", "x07", "x1")} for K in ("64", "16", "1")}
rt = {K: {n: {ax: T[n]["batches"][K]["ratio_to_ResNet10"][ax] for ax in ("time", "energy")} for n in ("x07", "x1")} for K in mk}
json.dump(dict(figure="fig_samearea", split="development, seed 0 for the accuracies of the fronts; gains as before", reading=OLD["reading"], chip="242 cores, inter-pass buffer of 40,960 bytes, shared barriers, every network at its fastest schedule at each batch", panels=pan, marks=mk["64"], ratios=rt["64"], marks_by_batch=mk, ratios_by_batch=rt, gains=OLD["gains"], equal_cost_intervals=eq, networks=dict(single=sorted(map(name, ONE)), multi=sorted(map(name, MUL))),
    note="multi: both sides may use the batch pipeline (inputs in flight), the old data had one input at a time for the multi-pass side", sources=dict(prices=SH + "/out/b40/price", tree=COMMIT, gains=OLD["sources"]["gains"])), open(SH + "/fronts.json", "w"), indent=1)
for k, v in eq.items(): print(k, [(i["leader"], i["from_"], i["to"], [d for d in i["multi_minus_single_pp"] if d is not None][:1] + [d for d in i["multi_minus_single_pp"] if d is not None][-1:]) for i in v])

ARCH = dict(fill="R10-s128_224_256_256", near="R18-s64_128_128_256", x07="R18-w071", x1="R18-w100"); bs, ws, bc = np.geomspace(10, 2000, 47), np.geomspace(.03, 100, 61), np.geomspace(10, 2000, 200); D = {(p.id, p.K): p for p in P}
V = lambda ps: {k: np.array([getattr(p, k) for p in ps]) for k in ("steps", "lane", "kept", "link", "barriers", "WB", "dyn", "wr", "host", "watts")}
def tm(v, b, w): return v["steps"] + v["lane"] + v["kept"] + v["link"] + v["barriers"] * b * 1e-3 + v["WB"] * max(w, TS) * 1e-3
def en(v, b, w): return v["dyn"] + v["barriers"] * ES + v["wr"] + v["host"] + v["watts"] * tm(v, b, w)
def even(m, f, b, F, lo=TS, hi=1e6):
    r = lambda w: F(m, b, w).min() / F(f, b, w).min()
    if r(lo) > 1: return None
    if r(hi) < 1: return float("inf")
    for _ in range(70): mid = (lo * hi) ** .5; lo, hi = (mid, hi) if r(mid) < 1 else (lo, mid)
    return (lo * hi) ** .5
rd = lambda x: None if x is None or not np.isfinite(x) else float(f"{x:.6g}"); out = dict(what="ratio of the multi-pass design to the single-load ResNet-10 (128, 224, 256, 256), both with shared barriers; below 1 the multi-pass design needs less", tree=COMMIT, grid=dict(barrier_ns=[rd(b) for b in bs], write_ns_per_byte=[rd(w) for w in ws], order="ratio[write][barrier]"), nominal=dict(barrier_ns=B0, write_ns_per_byte=W0), dram_floor_ns_per_byte=TS, closed_form_check=dict(zip(("points", "time", "energy"), M.load(SH + "/out/b40/price_points")[2])), maps={}, versus_ResNet18_64_128_128_256={})
for K in (64, 16, 1):
    for a in ("x1", "x07"):
        for base in ("fill", "near"):
            for mode in ("fixed", "best"):
                pick = lambda n: [D[T[n]["batches"][str(K)]["plan"], K]] if mode == "fixed" else [p for p in P2 if p.K == K and p.arch == ARCH[n] and (p.store == "none") == (n in ("fill", "near"))]
                fp, mp = pick(base), pick(a); f, m = V(fp), V(mp); at = {f"{b} ns": rd(tm(m, b, W0).min() / tm(f, b, W0).min()) for b in (10, 22, 100, 465, 2000)}; G = dict(ratio_at_nominal_write=at, write_time_of_equal_speed={f"{b} ns": rd(even(m, f, b, tm)) for b in (10, 22, 100, 465, 2000)}, energy_ratio_at_nominal=rd(en(m, B0, W0).min() / en(f, B0, W0).min()), candidates=[len(mp), len(fp)])
                if base == "near": out["versus_ResNet18_64_128_128_256"][f"{a}|batch {K}|{mode}"] = G; continue
                for q, F in (("time", tm), ("energy", en)): G[q] = dict(ratio=[[rd(F(m, b, w).min() / F(f, b, w).min()) for b in bs] for w in ws], break_even_curve=[[rd(b), rd(even(m, f, b, F))] for b in bc])
                if mode == "best": G["plan"] = [[mp[int(tm(m, b, w).argmin())].id for b in bs] for w in ws]; G["single_load_plan"] = [fp[int(tm(f, b, W0).argmin())].id for b in bs]
                out["maps"][f"{a}|batch {K}|{mode}"] = G; print(a, K, mode, "ratio", {k: round(v, 3) for k, v in at.items()}, "equal speed", G["write_time_of_equal_speed"], "energy", G["energy_ratio_at_nominal"])
out["marks"] = json.load(open("records/refinement/barrier_time/map.json"))["marks"]; json.dump(out, open(SH + "/map.json", "w"), separators=(",", ":"))

def terms(p): h = p.link; store = p.kept; w = p.WB * max(W0, TS) * 1e-3; return dict(comp=p.t0 - w - h - store, write=w + store, host=h, dyn=p.dyn + p.barriers * ES, wr=p.wr, st=p.watts, hostE=p.host)
def price(x, f): t = x["comp"] * f["comp_t"] + x["write"] * f["write_t"] + x["host"] * f["host_t"]; return t, x["dyn"] * f["comp_e"] + x["wr"] * f["write_e"] + x["st"] * f["stat_e"] * t + x["hostE"] * f["host_e"]
KEYS, RG, n = ("comp_t", "write_t", "host_t", "comp_e", "write_e", "stat_e", "host_e"), dict(t=(.284, 3.98), e=(.429, 2.581)), 100_000; q3 = lambda v: [float(np.percentile(v, p)) for p in (5, 50, 95)]; dr = {}
for K in (64, 16):
    for base in ("fill", "near"):
        for a in ("x1", "x07"):
            for mode in ("shared by both designs", "separate for each design"):
                g = np.random.default_rng(20261228); draw = lambda: {k: np.exp(g.uniform(np.log(1 / RG["t" if k.endswith("_t") else "e"][1]), np.log(1 / RG["t" if k.endswith("_t") else "e"][0]), n)) for k in KEYS}; f0, f1 = draw(), draw(); f1 = f0 if mode.startswith("shared") else f1
                (t0, e0), (t1, e1) = price(terms(D[T[base]["batches"][str(K)]["plan"], K]), f0), price(terms(D[T[a]["batches"][str(K)]["plan"], K]), f1); dr[f"batch {K} | {a} over {base} | {mode}"] = dict(time_ratio_5_50_95=q3(t1 / t0), energy_ratio_5_50_95=q3(e1 / e0), share_faster=float((t1 < t0).mean()), share_less_energy=float((e1 < e0).mean()))
json.dump(dict(draws=n, seed=20261228, ranges=RG, note="the barriers are part of the compute term, as before", pairs=dr), open(SH + "/draws.json", "w"), indent=1)
for k, v in dr.items(): print(k, [round(x, 2) for x in v["time_ratio_5_50_95"]], f"faster {100 * v['share_faster']:.1f}%", [round(x, 2) for x in v["energy_ratio_5_50_95"]], f"less {100 * v['share_less_energy']:.1f}%")
