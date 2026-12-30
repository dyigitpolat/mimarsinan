""
import sys, os, json, time, hashlib, dataclasses
from pathlib import Path
sys.dont_write_bytecode = True
T = Path(os.environ["T"]); REQ = {r["id"]: r for r in json.loads(Path(sys.argv[3] if len(sys.argv) > 3 else T / "out/requests.json").read_text())}
D = Path(sys.argv[1]); D.mkdir(parents=True, exist_ok=True)
clock = lambda: (time.process_time(), time.time())
def timed(steps, name, work):
    a = clock(); v = work(); b = clock(); s = steps.setdefault(name, [0.0, 0.0]); s[0] += b[0] - a[0]; s[1] += b[1] - a[1]; return v
sha = lambda x: hashlib.sha256(x if isinstance(x, bytes) else repr(x).encode()).hexdigest()[:16]
def facts(sch):
    P = sch.noc.pass_programs; loads = [p for p in P if not p.resident]
    rows = [(p.core_cells, bool(p.resident), p.core_tile_cells, p.core_geometry, p.schedule_resident_cores, tuple(sorted(p.dark_cores or ()))) for p in P]
    return dict(digest=sha((sch.noc.pass_programs, sch.noc.pass_placements)), content=sha((rows, sch.noc.pass_placements)), passes=len(P), loading_passes=len(loads), widest_pass=max(int(p.tiles) for p in P), cells_loaded=sum(sum(p.core_cells) for p in loads))
class K:
    ""
    def __init__(s):
        import klib, importlib.util
        spec = importlib.util.spec_from_file_location("price40_ro", "records/revision/equal_area/scripts/price40.py".replace("/home/user", os.environ.get("HOMEROOT", "/home/user"))); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        s.k = klib; s.p = m.P40("R18-w100"); s.commit = klib.commit()
    def run(s, r, steps):
        W, tc, p = s.p.W, s.p.tc, s.p; C = [{"count": r["N"], "has_bias": True, "max_axons": r["axons"], "max_neurons": r["neurons"]}]; decl = {**r["keys"], "carry_input_slots": 16}; row = Path(r["row"])
        base = tc.platform(row, cores=C, declare=decl); cen = timed(steps, "layout", lambda: tc.LD.shape_census(p.net, base)); tiles = timed(steps, "layout", lambda: tc.LD.packed_tiles(cen, base))
        sch, mark = timed(steps, "plan", lambda: tc.schedule(p.net, cen, base, tiles, 3000.0))
        if sch is None or sch.refusal is not None: return None, str(mark or sch.refusal)[:700], []
        buf = int(base.get("carry_buffer_bytes") or 0); out = []
        def one(chip, store, k):
            pl = p.platform(chip, store, C, k, decl, buf, row, r["tile"]); pr, m = tc.price_candidate(p.net, cen, sch, pl, 3000.0)
            if pr is None: return dict(refusal=str(m)[:400])
            f = s.k.fields(W, tc, sch, pl, pr); f["core_area_mm2"] = None if not f["area_mm2"] or not f["fixed_mm2"] else [a - b for a, b in zip(f["area_mm2"], f["fixed_mm2"])]
            return {q: f[q] for q in ("t_us", "e_uJ", "area_mm2", "fixed_mm2", "core_area_mm2", "passes", "written", "refused", "life_h")}
        for chip, store, k in r["points"]: out.append(dict(chip=r["tile"] if chip == "study" else "generic_estimated_22nm", store=store, K=k, **timed(steps, "price", lambda: one(chip, store, k))))
        return sch, None, out
class X:
    ""
    def __init__(s):
        os.environ.setdefault("EXP1_TMP", str(T / "tmp/profiles")); sys.path.insert(0, "records/revision/exploration".replace("/home/user", os.environ.get("HOMEROOT", "/home/user"))); import lib
        s.X = lib; s.case = lib.Case("C1", lib.TRAINED_CHIP); s.case.network; s.commit = lib.code_state()["commit"]
    def run(s, r, steps):
        X, case, order, n = s.X, s.case, r["keys"]["order"], r["N"]; out = []; cen = timed(steps, "layout", lambda: case.census(n)); sch = timed(steps, "plan", lambda: case.plan(cen, n, order))
        import klib; W = getattr(s, "W", None) or klib.load_w48(); s.W = W
        def one(store, k):
            pl = case.platform(n, order, store, k, True); pr = X.by_name(lambda: X.LD.price_scheduled(case.network, cen, sch, pl), "price"); a = W.candidate_axes(pr); t = (pr.write_law or {}).get("terms") or {}; q = lambda v, f: v and [x * f for x in v]
            fx = W.Toolchain.fixed_area_mm2(pl); ar = a.get("chip_area_mm2")
            return dict(t_us=q(t.get("e2e_latency_s"), 1e6), e_uJ=q(t.get("energy_per_inference_mj"), 1e3), area_mm2=ar, fixed_mm2=fx, core_area_mm2=None if not ar else [x - y for x, y in zip(ar, fx or [0, 0, 0])], passes=a["passes"], written=a["written_passes"], refused={}, life_h=t.get("lifetime_hours"))
        for _c, store, k in r["points"]: out.append(dict(chip="generic_estimated_22nm", store=store, K=k, **timed(steps, "price", lambda: one(store, k))))
        return sch, None, out
drivers = {}
for i in map(int, sys.argv[2].split(",")):
    f = D / f"{i}.json"
    if f.exists() and not json.loads(f.read_text()).get("error"): continue
    r = REQ[i]; steps = {}; a = clock()
    if r["driver"] not in drivers: drivers[r["driver"]] = timed(steps, "network, once per process", lambda: (K if r["driver"] == "k" else X)())
    d = drivers[r["driver"]]; o = dict(id=i, commit=d.commit)
    try:
        sch, refusal, prices = d.run(r, steps)
        if sch is None: o["refusal"] = refusal
        else: o.update(facts(sch)); o["prices"] = prices; o["as_searched"] = (r.get("expect_passes") is None or abs(o["passes"] - r["expect_passes"]) < .51) and (r.get("expect_digest") is None or o["digest"] == r["expect_digest"])
    except Exception as x:
        import traceback; o["error"] = f"{type(x).__name__}: {x}"[:900]; o["tb"] = traceback.format_exc()[-1500:]
    o["steps"] = steps; f.write_text(json.dumps(o, default=str)); print(i, r["src"][0], o.get("digest"), o.get("passes"), o.get("as_searched"), o.get("refusal") or o.get("error") or "", {k: round(v[0], 1) for k, v in steps.items()}, flush=True)
