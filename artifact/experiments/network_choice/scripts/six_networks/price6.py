""
from price40 import *
import mimarsinan.deployment_record.introspection.scaling_ladder as SLD
CAP = []; REAL = SLD.price_absolute
def spy(q, physics, **k):
    r = REAL(q, physics, **k)
    if k.get("writes") is not None: CAP.append((q, r))
    return r
SLD.price_absolute = spy
class PC(P40):
    def platform(s, chip, store, cores, k, decl, buf, row=ROW, tile="study_compass"):
        store, step, bar, w = store.split("@"); blocks = {}
        if s.buffer_rows(buf): blocks["b0_buffer"] = s.buffer_rows(buf)
        if s.store[store] is not None: blocks["store"] = s.store[store]
        r = lambda v, n: dict(nominal=float(v), unit="ns", evidence_kind="estimated", note=n)
        blocks["point"] = {"t_cycle": r(step, "grid point: step time"), "t_sync_barrier": r(bar, "grid point: pass barrier"), "t_program_per_byte": r(w, "grid point: write port")}
        return s.tc.priced_point(row, STUDY, tile, cores=cores, k=k, declare=decl, chip_rows=blocks)
if __name__ == "__main__":
    J = {j["id"]: j for j in json.loads(Path(sys.argv[1]).read_text())}; D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True); P = {}
    for i in sys.argv[3].split(","):
        j = J[i]; f = D / f"{i}.json"
        if f.exists() and not json.loads(f.read_text()).get("error"): continue
        if j["arch"] not in P: P.clear(); P[j["arch"]] = PC(j["arch"])
        CAP.clear(); st = "none" if j["side"] == "once" else "one"; q = P[j["arch"]].price(j["keys"], [("study", f"{st}@{a}@{b}@{w}") for a, b, w in j["points"]], cores=j["N"], ks=j["ks"], budget=3000.0); cells = [c for c in q["k"].values() if "refusal" not in c]
        if len(cells) == len(CAP):
            for c, (qq, r) in zip(cells, CAP): c["quantities"] = {x: qq.get(x).value for x in qq.keys()}; c["terms"] = {t.name: dict(nominal=t.band.nominal, unit=t.unit) for t in r.terms if t.band is not None}; c["watts"] = r.static_power.watts.nominal if r.static_power.watts else 0.0
        else: q["capture"] = [len(cells), len(CAP)]
        q.update(id=i, B=j["B"], N=j["N"], side=j["side"], commit=commit()); t = f.with_suffix(".tmp"); t.write_text(json.dumps(q, default=str)); t.rename(f); print(i, q["wall"], q.get("error") or q.get("refusal") or {k: v["t_us"] and round(v["t_us"][1], 2) for k, v in list(q["k"].items())[:5]}, q.get("capture"), flush=True)
