""
import json, sys, numpy as np; sys.path.insert(0, "records/refinement/barrier_time/scripts"); from model import *
P, bad, chk = load(); FILL = "R10-s128_224_256_256"; ARCH = dict(x1="R18-w100", x07="R18-w071", half_multi="R18-w050"); FIX = {("fill", 64): "s_R10-s128_224_256_256_N242_B16", ("fill", 16): "s_R10-s128_224_256_256_N242_B16", ("fill", 1): "s_R10-s128_224_256_256_N242_B1", "x1": "k137", "x07": "k113"}
D = {(p.id, p.K): p for p in P}; bs = np.geomspace(50, 2000, 41); ws = np.geomspace(.03, 100, 61); bc = np.geomspace(1, 2000, 200)
V = lambda ps: {k: np.array([getattr(p, k) for p in ps]) for k in ("steps", "lane", "kept", "link", "barriers", "WB", "dyn", "wr", "host", "watts")}
def T(v, b, w): return v["steps"] + v["lane"] + v["kept"] + v["link"] + v["barriers"] * b * 1e-3 + v["WB"] * max(w, TS) * 1e-3
def E(v, b, w): return v["dyn"] + v["barriers"] * ES + v["wr"] + v["host"] + v["watts"] * T(v, b, w)
def side(a, K, fixed): ps = [D[FIX[a, K] if a == "fill" else FIX[a], K]] if fixed else [p for p in P if p.K == K and p.N == 242 and p.arch == (FILL if a == "fill" else ARCH[a]) and (p.store == "none") == (a == "fill")]; return ps, V(ps)
def even(m, f, b, F, lo=TS, hi=1e6):
    ""
    r = lambda w: F(m, b, w).min() / F(f, b, w).min()
    if r(lo) > 1: return None
    if r(hi) < 1: return float("inf")
    for _ in range(80): mid = (lo * hi) ** .5; lo, hi = (mid, hi) if r(mid) < 1 else (lo, mid)
    return (lo * hi) ** .5
def beven(m, f, w, F, lo=0.0, hi=1e5):
    r = lambda b: F(m, b, w).min() / F(f, b, w).min()
    if r(lo) < 1: return 0.0
    if r(hi) > 1: return None
    for _ in range(80): mid = (lo + hi) / 2; lo, hi = (mid, hi) if r(mid) > 1 else (lo, mid)
    return (lo + hi) / 2
rd = lambda x: None if x is None else (float(f"{x:.6g}") if np.isfinite(x) else None)
out = dict(what="ratio of the multi-pass design to the single-load ResNet-10 (128, 224, 256, 256) on the same 242 cores, per inference; below 1 the multi-pass design needs less", tree="frozen-rc3 0ed6a390", grid=dict(barrier_ns=[rd(b) for b in bs], write_ns_per_byte=[rd(w) for w in ws], order="ratio[write][barrier]"),
    nominal=dict(barrier_ns=B0, write_ns_per_byte=W0), dram_floor_ns_per_byte=TS, floor_note="One DDR4 device delivers a byte in 0.222 ns, so a faster write port changes nothing below this value.", closed_form_check=dict(points=chk[0], time=chk[1], energy=chk[2]), maps={})
for K in (64, 16, 1):
    for a in ("x1", "x07"):
        for mode in ("fixed", "best"):
            fp, f = side("fill", K, mode == "fixed"); mp, m = side(a, K, mode == "fixed"); G = {}
            for q, F in (("time", T), ("energy", E)):
                R = np.array([[F(m, b, w).min() / F(f, b, w).min() for b in bs] for w in ws]); G[q] = dict(ratio=[[rd(x) for x in r] for r in R], break_even_curve=[[rd(b), rd(even(m, f, b, F))] for b in bc], barrier_break_even_at_nominal_write=rd(beven(m, f, W0, F)), write_break_even_at_nominal_barrier=rd(even(m, f, B0, F)))
                if mode == "best": G[q]["plan"] = [[mp[int(F(m, b, w).argmin())].id for b in bs] for w in ws]; G[q]["single_load_plan"] = [fp[int(F(f, b, W0).argmin())].id for b in bs]
            if mode == "best": G["candidates"] = dict(multi_pass=len(mp), single_load=len(fp))
            G["at"] = {f"{b:g} ns, {w:.3g} ns per byte": dict(time=rd(T(m, b, w).min() / T(f, b, w).min()), energy=rd(E(m, b, w).min() / E(f, b, w).min())) for b in (1, 11, 22, 50, 100, 113, 465, 600, 2000) for w in (TS, W0, 1.0, 3.125, 80.0)}
            out["maps"][f"{a}|batch {K}|{mode}"] = G; print(a, K, mode, "barrier even", G["time"]["barrier_break_even_at_nominal_write"], "write even", G["time"]["write_break_even_at_nominal_barrier"], "@100", rd(even(m, f, 100, T)), "@1", rd(even(m, f, 1, T)), "@2000", rd(even(m, f, 2000, T)), "| ratios @1/22/100/465/2000", [round(T(m, b, W0).min() / T(f, b, W0).min(), 3) for b in (1, 22, 100, 465, 2000)], "80ns/B", round(T(m, B0, 80).min() / T(f, B0, 80).min(), 2), "energy @465", rd(E(m, B0, W0).min() / E(f, B0, W0).min()), "e-even w", G["energy"]["write_break_even_at_nominal_barrier"], G.get("candidates"))
f64, x64, f16, x16 = (side(a, K, True)[1] for a, K in (("fill", 64), ("x1", 64), ("fill", 16), ("x1", 16))); R = lambda m, f, b, w: float(T(m, b, w)[0] / T(f, b, w)[0])
out["anchors"] = dict(ratio_465_nominal_64=[R(x64, f64, 465, W0), .390], ratio_100_nominal_64=[R(x64, f64, 100, W0), .58], ratio_2000_nominal_64=[R(x64, f64, 2000, W0), .32], write_break_even_465_64=[even(x64, f64, 465, T), 3.52], barrier_break_even_nominal_16=[beven(x16, f16, W0, T), 141], write_break_even_100_64=[even(x64, f64, 100, T), 1.1]); print(json.dumps(out["anchors"]))
out["marks"] = dict(chip_of_the_comparison=dict(barrier_ns=465, write_ns_per_byte=W0, source="supplement, Table samechip"), write_speeds=[
    dict(name="generic 22 nm SRAM", ns_per_byte=80, range=[4, 1000], kind="estimate", source="supplement, Table chipconstants"), dict(name="SRAM macro, 16 nm", ns_per_byte=3.125, range=[.687, 50], kind="derived from the publication, one 8-bit weight at a time", source="jiang2023a"),
    dict(name="one DDR4-2400 device (the feed of the port)", ns_per_byte=TS, kind="derived", source="wang2020shuhai"), dict(name="port at 1.5 GHz fed by eight DDR4 devices", ns_per_byte=1 / 36, kind="derived", source="wang2020shuhai", note="left of the map's range (0.028)"),
    dict(name="Loihi configuration port", ns_per_byte=142.7, range=[2.55, 636], kind="scaled from TrueNorth and the generic chip", source="davies2018loihi, akopyan2015truenorth", note="outside the map"), dict(name="HERMES-64, one core of 65,536 cells at a time", ns_per_byte=5.092e6 / 32768, kind="derived, 32 KB of 4-bit weights in 5.09 ms", source="gallo2022a", note="outside the map"),
    dict(name="ISAAC-like configuration port", ns_per_byte=326, kind="scaled", note="outside the map, its cell writes take far longer"), dict(name="TrueNorth", ns_per_byte=800, kind="derived", source="akopyan2015truenorth", note="outside the map"), dict(name="ODIN", ns_per_byte=2133, kind="derived", source="frenkel2018a", note="outside the map"), dict(name="NeuRRAM", ns_per_byte=2.24e5, kind="published, 56 us per cell, four cells per byte of 4-bit weights", source="wan2022a", note="outside the map")],
    barriers=[dict(name="Loihi, 1 to 32 tiles", ns=[113, 465], kind="published", source="davies2018loihi Table 2"), dict(name="declared range of the chip descriptions", ns=[100, 2000], kind="estimate"), dict(name="hardware barrier tree, 1 to 2 cycles of the 91 MHz clock", ns=[11, 22], kind="our estimate", note="left of the map")])
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
