""
import sys, json
from klib import *
import dataclasses
jobs = {j["id"]: j for j in json.loads((Path("records/revision/priced_results/out_rc3/jobs_fronts.json")).read_text())}; j = jobs[467]; P = Pricer(j["arch"]); tc = P.tc; out = {}
C = [{"count": 242, "has_bias": True, "max_axons": 256, "max_neurons": 64}]; decl = dict(j["keys"], carry_input_slots=16); base = tc.platform(ROW, cores=C, declare=decl); cen = tc.LD.shape_census(P.net, base); tiles = tc.LD.packed_tiles(cen, base); sch, mark = tc.schedule(P.net, cen, base, tiles, 900.0)
def dig(o, path="", depth=0, seen=set()):
    if depth > 5 or id(o) in seen: return
    seen.add(id(o))
    if isinstance(o, str):
        if "area_" in o and len(o) > 60: print(path, "::", o[:3000]); out.setdefault(path, o)
        return
    if isinstance(o, dict): [dig(v, f"{path}/{k}", depth + 1) for k, v in o.items()]
    elif isinstance(o, (list, tuple)): [dig(v, f"{path}[{i}]", depth + 1) for i, v in enumerate(o[:60])]
    elif dataclasses.is_dataclass(o): [dig(getattr(o, f.name), f"{path}.{f.name}", depth + 1) for f in dataclasses.fields(o)]
for chip, store in (("study", "none"), ("g22", "host")):
    pl = P.platform(chip, store, C, 64, decl, 32768); pr, m = tc.price_candidate(P.net, cen, sch, pl, 900.0); print("=====", chip, tc.fixed_area_mm2(pl)); b = pr.terms["program"]["chip_area_mm2"] if "program" in pr.terms else None; print(b); dig(pr, chip)
    ph = pl["platform_physics_resolved"]; out[chip + " constants"] = {k: v for k, v in ph["constants"].items() if k.startswith("area_")}; print({k: (v.get("low"), v.get("nominal"), v.get("high"), v.get("unit")) for k, v in out[chip + " constants"].items()}); print(json.dumps(pl.get("onchip_arithmetic"))[:500])
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
