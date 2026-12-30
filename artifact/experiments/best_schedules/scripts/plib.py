""
import sys, os, json, time
sys.argv, _argv = ["price.py"], sys.argv
from price import *
import price as _P
sys.argv = _argv
ROWS = dict(shared=ROW, unrolled=RA / "12_tcad_readiness/e2e/routeb/rows_r20/C1.T-INT.b.B5u.256x64/config.json", turn=RA / "12_tcad_readiness/e2e/routeb/rows_r20/C1.T-INT.b.B5m.256x64/config.json")
AREA_KEYS = ("area_mm2", "area_refused", "fixed_mm2")
class PX(PB):
    def one(s, keys, N, ks=(64,), row="shared", store=None, budget=3000.0, bar=None):
        ""
        s.cen = {k: v for k, v in s.cen.items() if False} if getattr(s, "_n", None) != (N, bool(keys.get("split_wide_layers"))) else s.cen; s._n = (N, bool(keys.get("split_wide_layers")))
        keys = {"carry_buffer_bytes": 40960, **keys}; out = {}
        if store is None:
            q = s.price(keys, [("study", "none")], cores=N, ks=ks[-1:], budget=budget, row=ROWS[row]); v = next(iter(q["k"].values()), {})
            if q.get("refusal") or q.get("error"): return dict(refusal=q.get("refusal") or q.get("error"), tb=q.get("tb"), k={})
            store = "none" if v.get("written") == 0 and not v.get("refused") else "one"
        if bar is not None and bar != 465: store = f"{store}@{bar}@{1e3 / 2912}"
        _P.CAP.clear(); q = s.price(keys, [("study", store)], cores=N, ks=ks, budget=budget, row=ROWS[row])
        if q.get("refusal") or q.get("error"): return dict(refusal=q.get("refusal") or q.get("error"), tb=q.get("tb"), k={})
        cells = [c for c in q["k"].values() if "refusal" not in c]; assert len(cells) == len(_P.CAP), (len(cells), len(_P.CAP), q["k"])
        for c, (qq, r) in zip(cells, _P.CAP): c["quantities"] = {x: qq.get(x).value for x in qq.keys()}; c["terms"] = {t.name: t.band.nominal for t in r.terms if t.band is not None}; c["watts"] = r.static_power.watts.nominal if r.static_power.watts else 0.0
        for key, c in q["k"].items():
            K = int(key.split("|")[2])
            if "refusal" in c: out[K] = dict(refusal=c["refusal"]); continue
            Q = c["quantities"]; T = c["terms"]; g = lambda k: Q.get(k, 0.0) or 0.0
            out[K] = dict(time_us=c["t_us"] and c["t_us"][1], energy_uJ=c["e_uJ"] and c["e_uJ"][1], refused=c["refused"], area_mm2=(c["area_mm2"][1] - c["fixed_mm2"][1]) if c["area_mm2"] else None, passes=g("pass_count"), barriers=g("sync_count"), writing=c["written"], write_B=c["write_B"], kept_B=g("carry_in_bytes") + g("carry_out_bytes"), steps=g("latency_steps"),
                          watts=c["watts"], terms=T, lanes=g("lane_ops") / (g("lanes_per_tile") * g("tiles")) / 842 if g("lanes_per_tile") else None, tiles=g("tiles"), onchip_B=g("carry_onchip_bytes"), quantities=Q)
        return dict(k=out, store=store, peak_B=q.get("peak_B"), wall=q["wall"])
def show(tag, r):
    if r.get("refusal"): print(tag, "REFUSED", r["refusal"][:300], (r.get("tb") or "")[-400:], flush=True); return
    for K, c in r["k"].items(): print(tag, "K", K, r["store"], {a: (round(c[a], 3) if isinstance(c[a], float) else c[a]) for a in ("time_us", "energy_uJ", "area_mm2", "passes", "barriers", "writing", "write_B", "kept_B", "lanes", "watts") if a in c}, "peak", r["peak_B"], c.get("refused") or c.get("refusal") or "", "wall", r["wall"], flush=True)
