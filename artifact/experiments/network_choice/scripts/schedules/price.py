""
from price40 import *
import mimarsinan.deployment_record.introspection.scaling_ladder as SLD
CAP = []; REAL = SLD.price_absolute
def spy(q, physics, **k):
    r = REAL(q, physics, **k)
    if k.get("writes") is not None: CAP.append((q, r))
    return r
SLD.price_absolute = spy
class PB(P40):
    def platform(s, chip, store, cores, k, decl, buf, row=ROW, tile="study_compass"):
        if "@" not in store: return super().platform(chip, store, cores, k, decl, buf, row, tile)
        assert chip == "study"; store, ns, w = store.split("@"); blocks = {}
        if s.buffer_rows(buf): blocks["b0_buffer"] = s.buffer_rows(buf)
        if s.store[store] is not None: blocks["store"] = s.store[store]
        r = lambda v, u, n: dict(nominal=float(v), unit=u, evidence_kind="estimated", note=n)
        blocks["point"] = {"t_sync_barrier": r(ns, "ns", "grid point: pass barrier"), "t_program_per_byte": r(w, "ns", "grid point: write port")}
        return s.tc.priced_point(row, STUDY, tile, cores=cores, k=k, declare=decl, chip_rows=blocks)
if __name__ == "__main__":
    jobs = {j["id"]: j for j in json.loads(Path(sys.argv[1]).read_text())}; D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True); P = {}; head = commit(); extra = sys.argv[4].split(",") if len(sys.argv) > 4 else []
    for i in sys.argv[3].split(","):
        f = D / f"{i}.json"
        if f.exists() and not json.loads(f.read_text()).get("error"): continue
        j = jobs[i]; a = j["arch"]; ks = [k for k in (KS if "once" in str(j.get("side")) else KS + (128, 256)) if k % j["B"] == 0]
        if a not in P: P.clear(); P[a] = PB(a)

        CAP.clear(); q = P[a].price(j["keys"], [("study", "none")], cores=j["N"], ks=ks[-1:], budget=3000.0); v = next(iter(q["k"].values()), {}); st = "none" if v.get("written") == 0 and not v.get("refused") else "one"
        CAP.clear(); q = P[a].price(j["keys"], [("study", st)] + [("study", f"{st}@{e}") for e in extra], cores=j["N"], ks=ks, budget=3000.0); cells = [c for c in q["k"].values() if "refusal" not in c]
        if len(cells) == len(CAP):
            for c, (qq, r) in zip(cells, CAP): c["quantities"] = {x: qq.get(x).value for x in qq.keys()}; c["terms"] = {t.name: dict(nominal=t.band.nominal, unit=t.unit, source=t.source) for t in r.terms if t.band is not None}; c["watts"] = r.static_power.watts.nominal if r.static_power.watts else 0.0; c["watts_basis"] = r.static_power.parts
        else: q["capture"] = [len(cells), len(CAP)]
        q.update(id=i, commit=head, B=j["B"], N=j["N"], store=st, src=j["src"]); t = f.with_suffix(".tmp"); t.write_text(json.dumps(q, default=str)); t.rename(f)
        print(i, a, j["B"], st, q.get("wall"), q.get("refusal") or q.get("error") or {k: round(v["t_us"][1], 3) if v.get("t_us") else (v.get("refusal") or v.get("refused")) for k, v in q["k"].items()}, q.get("capture"), flush=True)
