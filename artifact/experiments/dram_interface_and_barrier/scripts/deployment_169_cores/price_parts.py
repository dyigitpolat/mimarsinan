import json, os, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from nets import *
os.environ["K"] = str(R / "priced_results"); os.environ.setdefault("OUT", str(B3 / "tmp")); sys.path[:0] = [str(R / "priced_results/scripts"), str(Path(os.environ["WT"]) / "scripts")]
import klib, inspect
doc, *_ = document("x1", 1); pc = doc["platform_constraints"]; P = klib.Pricer(NETS["x1"][4]); decl = {k: v for k, v in pc.items() if k not in ("target", "target_overrides", "quantizer_state")}
j = next(x for x in json.loads((R / "dram_interface/out/jobs_n169.json").read_text()) if x["id"] == "n169_1"); q = json.loads((R / "dram_interface/price/n169_1.json").read_text())["k"]["study|one|64"]
print("price signature", inspect.signature(P.price)); print("doc only", {k: str(v)[:80] for k, v in decl.items() if k not in j["keys"]}); print("job only", {k: v for k, v in j.items() if k not in ("keys", "expect")})
C = [{"count": 169, "has_bias": True, "max_axons": 256, "max_neurons": 64}]
for name, keys, kw in (("document, default cores", decl, {}), ("document, 169 cores", decl, {"cores": 169}), ("job, 169 cores", j["keys"], {"cores": 169})):
    try:
        r = P.price(keys, [("study", "one")], **kw)["k"]["study|one|64"]; print(name, r["t_us"][1], r["e_uJ"][1], r.get("area_mm2"), r["passes"], r["written"])
        for part in ("parts_us", "parts_uJ"): print("   ", part, {k: (r[part][k], q[part].get(k)) for k in r[part] if r[part][k] != q[part].get(k)} if isinstance(r[part], dict) else (r[part], q[part]))
    except Exception as e: print(name, type(e).__name__, str(e)[:300])
