""
from price40 import *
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
        if f.exists(): continue
        if j["arch"] not in P: P.clear(); P[j["arch"]] = PC(j["arch"])
        st = "none" if j["side"] == "once" else "one"; q = P[j["arch"]].price(j["keys"], [("study", f"{j.get('store', st)}@{a}@{b}@{w}") for a, b, w in j["points"]], cores=242, ks=j["ks"], budget=3000.0)
        q.update(id=i, B=j["B"], commit=commit()); f.write_text(json.dumps(q, default=str)); print(i, q["wall"], q.get("error") or q.get("refusal") or {k: v["t_us"] and round(v["t_us"][1], 2) for k, v in list(q["k"].items())[:4]}, flush=True)
