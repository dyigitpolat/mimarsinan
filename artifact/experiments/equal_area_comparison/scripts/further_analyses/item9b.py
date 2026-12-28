""
import json, sys, os, time
from collections import OrderedDict
sys.dont_write_bytecode = True; sys.path.insert(0, "records/revision/budget_notes/scripts"); t0 = time.time()
import ab_lib as A
B, L, C, np = A.B, A.L, A.C, A.np; K, CF, X9, PV, PM = B.K, B.CF, B.X9, B.PV, B.PM; K42 = K.K42
B.eval_cache("records/revision/cost_analyses/out/evc_main"); SEL = B.r5_spec("P0"); S = float(B.S_AU_CONV); c0, tot, *_ = L.cnt_vectors(B.LABELS); c0 = list(c0)
seed0 = json.load(open("records/revision/filling_networks/results.json"))["seed0"]; enc = lambda ch: float(sum(int(c) * 10 ** (4 * (3 - i)) for i, c in enumerate(ch))); own = X9.channels
def channels(c, w, rule="layer"):
    if w > 1e6: n = int(w); return (n // 10 ** (4 * (3 - (64, 128, 256, 512).index(c)))) % 10 ** 4
    return own(c, w, rule)
X9.channels = channels; fams, cn_new = [], []
for r in seed0:
    if r["arch"] in ("R18-w050", "R18-k064"): continue
    CF.WIDTHS_ALL[r["arch"]] = enc(r["channels"]); fams.append(CF.Fam(r["arch"] + " b4444", r["arch"][:3], r["arch"], (4, 4, 4, 4), False)); cn_new.append(r["dev_teacher"])
OLD = (list(K.FAM), K.M, K.I_REF); out = OrderedDict()
if sys.argv[2] == "lat":
    B._load_caches()
    pt = B.point_P0(SEL); ctxn, mod, Kk = sys.argv[3].split("|"); Kk = int(Kk); Go, ux, _ = B.lat_group(ctxn, mod, Kk, pt, S, A.F, ta=8); t1 = time.time() - t0
    K.FAM, K.M, K.I_REF = [OLD[0][OLD[2]]] + fams, 1 + len(fams), 0; ref = tuple(X9.census(CF.member(K.FAM[0], g)).tiles for g in PV.GEOMS.values()); plan = K42.plan_full
    K42.plan_full = lambda tiles, live, Ce: plan(tiles, live, Ce) if tiles in ref else None
    Gn, un, _ = B.lat_group(ctxn, mod, Kk, pt, S, A.F, ta=8); assert abs(un / ux - 1) < 1e-12
    cnt = {("o", i): c for i, c in enumerate(c0)} | {("n", i + 1): c for i, c in enumerate(cn_new)}; name = {("o", i): B.LABELS[i] for i in range(len(c0))} | {("n", i + 1): f.label for i, f in enumerate(fams)}
    def sets(G, tag, f, ap, am, lb, only_once=False):
        per = G["per_f1"] if f == 1.0 else G["per_f2"]; area = G["area_t"] * S + G["wm_mm2"] + ap * (G["P"] - K.PORT_DEFAULT) * K.A_REF; adm = (area <= am * K.A_L + 1e-9) & np.isin(G["P"], K.PORTS) & np.isfinite(per) & (per <= lb * float(G["L_unit"]))
        if tag == "n": adm = adm & (G["m"] > 0) & G["fits"]
        return {(tag, int(i)) for i in np.unique(G["m"][adm])}, {(tag, int(i)) for i in np.unique(G["m"][adm & G["fits"]])}
    for am in K.AREA_MULT:
        for lb in K.LBUD:
            r = {}
            for added in (False, True):
                g, pr = [], set()
                for f in (1.0, 2.0):
                    for ap in K.A_P:
                        J, F1 = sets(Go, "o", f, ap, am, lb)
                        if added: a, b = sets(Gn, "n", f, ap, am, lb); J, F1 = J | a, F1 | b
                        if not J or not F1: g.append(None); continue
                        j, s = (max(q, key=lambda i: (cnt[i], i[0] == "o", -i[1])) for q in (J, F1)); g.append((cnt[j] - cnt[s]) * 100.0 / tot); pr.add((name[j], name[s]))
                r["after" if added else "before"] = None if None in g else round(float(min(g)), 4); r["pairs_" + ("after" if added else "before")] = sorted(pr)
            out[f"{ctxn} | {mod} | K{Kk} | {am:g} | {lb:g}"] = r
    print(sys.argv[3], round(t1), round(time.time() - t0), "s; gains before", sum((v["before"] or 0) > 0 for v in out.values()), "after", sum((v["after"] or 0) > 0 for v in out.values()), "of", len(out), "undefined", sum(v["before"] is None for v in out.values()))
else:
    SH, N = int(sys.argv[3]), int(sys.argv[4]); RD, _ = A.rows(SEL); U0 = B.units(RD, B.point_P0(SEL), A.F); base = len(B.LABELS); K42.FAM, K.FAM = fams, fams; B.FAM.update({f.label: f for f in fams}); B.LABELS.extend(f.label for f in fams); price = X9.price
    X9.price = lambda m, cap, t, Kk, arm="residency", *a, **k: price(m, cap, t, Kk, arm, *a, **k) if X9.census(m).F <= cap else None
    RN = B.Rows([c for c in K.CAPS if 144 <= c <= 1152], cache_dir=None, name=None, r5=SEL); cnt = np.array(c0 + cn_new); pts, _ = A.grid_points(); pts = [p for p in pts if p["tag"].startswith("box") or p["tag"] == "P0"]
    for p in pts[SH::N]:
        with L.Swap(B, [RD, RN], store=A.swap_of(p)):
            pt = A.make_pt(p["spec"], SEL); po, pn = RD.price(pt, S, A.F), RN.price(pt, S, A.F); r = {}
            for mode, U in (("fixed", U0), ("moving", B.units(RD, pt, A.F))):
                for added in (False, True):
                    n = small = 0
                    for Kk in PV.KS:
                        for am in K.AREA_MULT:
                            for b in PV.BETAS:
                                g = []
                                for f in K.F_BAND:
                                    for a_m in PM.AREA_MODELS:
                                        adm = (RD.Kv == Kk) & (RD.area(a_m, S, A.F) <= am * B.A_L + 1e-9) & (po[("E", f)] <= b * U[Kk]); J = set(RD.li[adm].tolist()); F1 = set(RD.li[adm & RD.fits].tolist())
                                        if added: x = set(RN.li[(RN.Kv == Kk) & (RN.area(a_m, S, A.F) <= am * B.A_L + 1e-9) & (pn[("E", f)] <= b * U[Kk])].tolist()); J |= x; F1 |= x
                                        g.append(None if not J or not F1 else (max(cnt[i] for i in J) - max(cnt[i] for i in F1)) * 100.0 / tot)
                                v = None if None in g else min(g); n += v is not None and v > 1e-9
                    r[f"{mode}{' + added' if added else ''}"] = n
            out[p["tag"]] = r
    print("shard", SH, len(out), round(time.time() - t0), "s", {m: (min(v[m] for v in out.values()), max(v[m] for v in out.values())) for m in next(iter(out.values()))}, out.get("P0"))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=lambda x: x.item())
