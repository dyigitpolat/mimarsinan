""
from plib import *
def slots(tc):
    ""
    own = tc.platform
    def platform(config_path, *, chip=None, declare=None, **k):
        d = dict(declare or {})
        if chip is not None and d.get("carry_input_slots", 16) != 16: v = d.pop("carry_input_slots"); d["target_overrides"] = {**(d.get("target_overrides") or {}), "carry_input_slots": {"value": v, "note": "buffer sweep of Amendment 11: the chip holds the values of more inputs at once"}}
        return own(config_path, chip=chip, declare=d, **k)
    tc.platform = platform
BARS = (0, 10, 30, 60, 113, 200, 300, 380, 465, 550, 700, 1000, 1400, 2000); jobs = {j["id"]: j for j in json.load(open(sys.argv[1]))}; D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True); P = {}
for i in sys.argv[3].split(","):
    f = D / f"{i}.json"; j = jobs[i]; a = j["arch"]
    if f.exists(): continue
    if a not in P: P.clear(); P[a] = PX(a); slots(P[a].tc)
    s = P[a]; mk = (j["N"], bool(j["keys"].get("split_wide_layers"))); s.cen = s.cen if getattr(s, "_n", None) == mk else {}; s._n = mk; keys = {"carry_buffer_bytes": 40960, **j["keys"]}
    q = s.price(keys, [("study", "none")], cores=j["N"], ks=j["ks"][-1:], budget=3000.0, row=ROWS["shared"]); v = next(iter(q["k"].values()), {}); r = dict(id=i, arch=a, N=j["N"], keys=j["keys"], bar={})
    if q.get("refusal") or q.get("error"): r["refusal"] = q.get("refusal") or q.get("error")
    else:
        st = "none" if v.get("written") == 0 and not v.get("refused") else "one"; bars = j.get("bars") or BARS; q = s.price(keys, [("study", f"{st}@{b}@{1e3 / 2912}") for b in bars], cores=j["N"], ks=j["ks"], budget=3000.0, row=ROWS["shared"]); r.update(store=st, wall=q.get("wall"), peak_B=q.get("peak_B"))
        if q.get("refusal") or q.get("error"): r["refusal"] = q.get("refusal") or q.get("error")
        for key, c in q["k"].items():
            _c, sto, k = key.split("|"); b = sto.split("@")[1]
            r["bar"].setdefault(b, {})[k] = dict(refusal=c["refusal"]) if "refusal" in c else dict(time_us=c["t_us"] and c["t_us"][1], energy_uJ=c["e_uJ"] and c["e_uJ"][1], refused=c["refused"], passes=c["passes"], writing=c["written"], area_mm2=(c["area_mm2"][1] - c["fixed_mm2"][1]) if c.get("area_mm2") else None, area_refused=c.get("area_refused"))
    t = f.with_suffix(".tmp"); t.write_text(json.dumps(r, default=str)); t.rename(f); print(i, r.get("refusal") or {b: round(list(x.values())[0].get("time_us") or -1, 3) for b, x in r["bar"].items()}, r.get("wall"), flush=True)
