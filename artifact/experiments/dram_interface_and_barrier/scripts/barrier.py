""
from price40 import *
class PB(P40):
    def platform(s, chip, store, cores, k, decl, buf, row=ROW, tile="study_compass"):
        if "@" not in store: return super().platform(chip, store, cores, k, decl, buf, row, tile)
        assert chip == "study"; store, ns = store.split("@"); blocks = {}
        if s.buffer_rows(buf): blocks["b0_buffer"] = s.buffer_rows(buf)
        if s.store[store] is not None: blocks["store"] = s.store[store]
        blocks["barrier"] = {"t_sync_barrier": dict(nominal=float(ns), unit="ns", evidence_kind="estimated", note=f"pass barrier set to {ns} ns, a point of the declared range 100 to 2,000 ns")}
        return s.tc.priced_point(row, STUDY, tile, cores=cores, k=k, declare=decl, chip_rows=blocks)
if __name__ == "__main__":
    jobs = {str(j["id"]): j for j in json.loads(Path(sys.argv[1]).read_text())}; D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True); P = {}; head = commit()
    for i in sys.argv[3].split(","):
        f = D / f"{i}.json"; j = jobs[i]; a = j["arch"]; st = "none" if j["side"] == "once" else "one"
        if f.exists() and not json.loads(f.read_text()).get("error"): continue
        if a not in P: P.clear(); P[a] = PB(a)
        q = P[a].price(j["keys"], [("study", st)] + [("study", f"{st}@{ns}") for ns in (100, 465, 2000)], cores=j["N"], ks=[k for k in (16, 64) if k % j["B"] == 0], budget=3000.0); q.update(id=i, commit=head, B=j["B"], src=j.get("src"))
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(q, default=str)); t.rename(f); print(i, a, q.get("wall"), q.get("refusal") or q.get("error") or {k: v["t_us"][1] for k, v in q["k"].items() if v.get("t_us")}, flush=True)
