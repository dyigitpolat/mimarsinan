""
import json, sys, os, time
from collections import OrderedDict
sys.dont_write_bytecode = True; sys.path.insert(0, "records/revision/budget_notes/scripts"); t0 = time.time()
import ab_lib as A
B, L, C, np = A.B, A.L, A.C, A.np; K, CF, X9, PV, PM = B.K, B.CF, B.X9, B.PV, B.PM; K42 = K.K42
B.eval_cache("records/revision/cost_analyses/out/evc"); SEL = B.r5_spec("P0"); RD, _ = A.rows(SEL); pt = B.point_P0(SEL); U = B.units(RD, pt, A.F); S = B.S_AU_CONV; c0, tot, *_ = L.cnt_vectors(B.LABELS)
old = L.gap48(B, RD, pt, U, A.F, c0, tot); n_old = sum(1 for v in old.values() if v["gain"] and v["gain"] > 0); print("as printed", n_old, "of", len(old), round(time.time() - t0), "s", flush=True)

seed0 = {r["arch"]: r for r in json.load(open("records/revision/filling_networks/results.json"))["seed0"]}; NEW = OrderedDict()
def enc(ch): return float(sum(int(c) * 10 ** (4 * (3 - i)) for i, c in enumerate(ch)))
own = X9.channels
def channels(c, w, rule="layer"):
    if w > 1e6: n = int(w); return (n // 10 ** (4 * (3 - (64, 128, 256, 512).index(c)))) % 10 ** 4
    return own(c, w, rule)
X9.channels = channels
for a, r in seed0.items():
    if a in ("R18-w050", "R18-k064"): continue
    CF.WIDTHS_ALL[a] = enc(r["channels"]); f = CF.Fam(f"{a} b4444", a[:3], a, (4, 4, 4, 4), False); NEW[f.label] = dict(fam=f, count=r["dev_teacher"], channels=r["channels"], cores_packed=r["cores_one_copy"])
G = {}
for lb, v in NEW.items():
    v["tiles_by_geometry"] = {g: int(X9.census(CF.member(v["fam"], geom)).F) for g, geom in PV.GEOMS.items()}; print(lb, v["count"], v["channels"], "cores packed", v["cores_packed"], "tiles of the system model", v["tiles_by_geometry"], flush=True)
fams = [v["fam"] for v in NEW.values()]; K42.FAM, K.FAM = fams, fams; B.FAM.update({f.label: f for f in fams}); base = len(B.LABELS); B.LABELS.extend(f.label for f in fams)

price = X9.price
def once(m, cap, t, Kk, arm="residency", *a, **k): return price(m, cap, t, Kk, arm, *a, **k) if X9.census(m).F <= cap else None
X9.price = once
caps = [c for c in K.CAPS if c >= 144 and c <= 1152]; RN = B.Rows(caps, cache_dir=None, name=None, r5=SEL); print("rows of the added networks", len(RN.meta), "bad", RN.bad, "all at once", bool(np.all(RN.fits)), round(time.time() - t0), "s", flush=True)
po, pn = RD.price(pt, S, A.F), RN.price(pt, S, A.F); cnt = np.concatenate([np.asarray(c0), [v["count"] for v in NEW.values()]]); new, cells = 0, OrderedDict()
def read(UU, added=True):
    out = OrderedDict()
    for Kk in PV.KS:
        for am in K.AREA_MULT:
            for b in PV.BETAS:
                g, pairs = [], []
                for f in K.F_BAND:
                    for a_m in PM.AREA_MODELS:
                        adm = (RD.Kv == Kk) & (RD.area(a_m, S, A.F) <= am * B.A_L + 1e-9) & (po[("E", f)] <= b * UU[Kk]); J = set(RD.li[adm].tolist()); F1 = set(RD.li[adm & RD.fits].tolist())
                        if added: x = set(RN.li[(RN.Kv == Kk) & (RN.area(a_m, S, A.F) <= am * B.A_L + 1e-9) & (pn[("E", f)] <= b * UU[Kk])].tolist()); J |= x; F1 |= x
                        if not J or not F1: g.append(None); continue
                        j, s = (max(q, key=lambda i: (cnt[i], -i)) for q in (J, F1)); g.append((cnt[j] - cnt[s]) * 100.0 / tot); pairs.append((B.LABELS[j], B.LABELS[s]))
                out[f"K{Kk} {am:g}A_L {b:g}c_ref"] = dict(gain=None if None in g else round(float(min(g)), 4), pairs=sorted(set(pairs)))
    return out
chk = read(U, False); assert all(abs((chk[k]["gain"] or 0) - (old[k]["gain"] or 0)) < 1e-6 for k in old), "the printed counts are not reproduced"
r = read(U); by = {}; [by.__setitem__(k.split()[1], by.get(k.split()[1], 0) + 1) for k, v in r.items() if v["gain"] and v["gain"] > 0]; n = sum(1 for v in r.values() if v["gain"] and v["gain"] > 0)
byk = {}; [byk.__setitem__(k.split()[0], byk.get(k.split()[0], 0) + 1) for k, v in r.items() if v["gain"] and v["gain"] > 0]; o_by = {}; [o_by.__setitem__(k.split()[1], o_by.get(k.split()[1], 0) + 1) for k, v in old.items() if v["gain"] and v["gain"] > 0]
print("with the added networks", n, "of", len(r), by, byk, "| before", n_old, o_by)
for k in r: print(k, "before", old[k]["gain"], "after", r[k]["gain"], r[k]["pairs"][:2])
rows = [dict(network=B.LABELS[int(RN.li[i])], geometry=RN.meta[i]["geom"], tiles=RN.meta[i]["C"], needed=RN.meta[i]["F"], K=int(RN.Kv[i]), E_uJ=float(pn[("E", 2.0)][i]) * 1e6, t_us=float(pn["t"][i]) * 1e6, area_mm2=float(RN.area(PM.AREA_MODELS[0], S, A.F)[i])) for i in range(len(RN.meta))]
json.dump(dict(printed=n_old, with_added=n, by_area_before=o_by, by_area_after=by, by_batch_after=byk, cells={k: dict(before=old[k]["gain"], **r[k]) for k in r}, added={k: {a: b for a, b in v.items() if a != "fam"} for k, v in NEW.items()}, designs=rows, c_ref_uJ={str(k): float(v) * 1e6 for k, v in U.items()}, A_L=B.A_L), open(sys.argv[1], "w"), indent=1, default=str); print(round(time.time() - t0), "s")
