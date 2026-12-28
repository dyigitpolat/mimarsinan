""
from klib import *; import resource
PROF = json.loads((TREE / "src/mimarsinan/deployment_record/platform_physics/profiles/generic_estimated_22nm.json").read_text())["carry_buffer"]["rows"]
def between(b):
    lo, hi = max((r for r in PROF if r["bytes"] <= b), key=lambda r: r["bytes"]), min((r for r in PROF if r["bytes"] >= b), key=lambda r: r["bytes"]); f = math.log(b / lo["bytes"]) / math.log(hi["bytes"] / lo["bytes"]); out = {}
    for k in ("e_carry_buffer_per_byte", "p_carry_buffer_static_per_byte", "area_carry_buffer_per_byte"):
        out[k] = {**{e: lo[k][e] * (hi[k][e] / lo[k][e]) ** f for e in ("low", "nominal", "high")}, "unit": lo[k]["unit"], "evidence_kind": "derived", "citation": lo[k].get("citation") or "the chip's own rows", "derivation": f"log-log between the chip's rows at {lo['bytes']} and {hi['bytes']} B", "note": f"buffer of {b} B"}
    return out
class P40(Pricer):
    def platform(s, chip, store, cores, k, decl, buf, row=ROW, tile="study_compass"):
        if chip == "g22" and buf and not any(r["bytes"] == buf for r in PROF):
            blocks = {"b40_buffer": between(buf)} | ({} if store == "nohost" else {"host": s.host}) | ({"store": s.store["one"]} if store == "own" else {})
            return s.tc.platform(row, cores=cores, k=k, declare=decl, overrides=s.merge(blocks))
        return super().platform(chip, store, cores, k, decl, buf, row, tile)
if __name__ == "__main__":
    jobs = {str(j["id"]): j for j in json.loads(Path(sys.argv[1]).read_text())}; D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True); P = {}; head = commit()
    for i in sys.argv[3].split(","):
        f = D / f"{i}.json"
        if f.exists() and not json.loads(f.read_text()).get("error"): continue
        j = jobs[i]; a = j["arch"]
        if a not in P: P.clear(); P[a] = P40(a)
        q = P[a].price(j["keys"], [tuple(v) for v in j["variants"]], cores=j["N"], ks=[k for k in KS if k % j["B"] == 0], budget=3000.0); q.update(id=i, commit=head, B=j["B"]); x = j["expect"]
        s = next((v for v in q["k"].values() if "passes" in v), None)
        if s: q["check"] = dict(passes=abs(s["passes"] - x["P"] * j["B"]) < .51, writing_passes=s["written"] == x.get("written", 0), buffer=x.get("need") is None or q["peak_B"] <= x["need"] + 1.01)
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(q, default=str)); t.rename(f)
        print(i, a, q.get("wall"), q.get("refusal") or q.get("error") or q.get("check"), {k: v.get("refusal") or (v.get("refused") or "ok") for k, v in q["k"].items() if v.get("refusal") or v.get("refused")}, round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1), "GB", flush=True)
