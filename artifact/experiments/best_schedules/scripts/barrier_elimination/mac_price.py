""
from price40 import *
VAL = (0.15873015873015872, 0.421, 0.2105, 0.5 * 0.15873015873015872); SH = Path("records/refinement/barrier_elimination")
class PM(P40):
    def platform(s, chip, store, cores, k, decl, buf, row=ROW, tile="study_compass"):
        store, e = store.split("@"); blocks = {}
        if s.buffer_rows(buf): blocks["b0_buffer"] = s.buffer_rows(buf)
        if s.store[store] is not None: blocks["store"] = s.store[store]
        blocks["mac"] = {"e_mac": dict(nominal=float(e), unit="pJ", evidence_kind="estimated", note="energy per multiply-accumulate of 4-bit weights and 8-bit inputs at another operating point of jiang2023a")}
        return s.tc.priced_point(row, STUDY, tile, cores=cores, k=k, declare=decl, chip_rows=blocks)
T = json.load(open(SH / "table.json"))["designs"]; J = {j["id"]: j for f in (SH / "out/b40").glob("j_*.json") for j in json.load(open(f))}; O = {}
for n, st in (("fill", "none"), ("near", "none"), ("x07", "one"), ("x1", "one")):
    for i in sorted({T[n]["batches"][K]["plan"] for K in ("64", "16")}):
        ks = [int(K) for K in ("64", "16") if T[n]["batches"][K]["plan"] == i]; j = J[i]; q = PM(j["arch"]).price(j["keys"], [("study", f"{st}@{e}") for e in VAL], cores=242, ks=ks, budget=3000.0)
        assert not q.get("error") and not q.get("refusal"), q
        for k, v in q["k"].items(): _c, s, K = k.split("|"); O.setdefault(s.split("@")[1], {}).setdefault(K, {})[n] = dict(plan=i, energy_uJ=v["e_uJ"][1], time_us=v["t_us"][1])
        print(n, i, q["wall"], flush=True)
json.dump(O, open(sys.argv[1], "w"), indent=1)
