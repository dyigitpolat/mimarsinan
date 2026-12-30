""
import json; from pathlib import Path
PB = Path("records/refinement/best_schedules"); J = lambda p: json.load(open(PB / p)); OLD = J("out/p2/table.json")["rows"]; S = {c: J(f"out/ov/p2_{c}.json") for c in "ML"}; out = {}; chk = 0.0
def pr(i):
    f = PB / f"out/ov/p2price/{i}.json"
    if not f.exists(): return None
    h = json.load(open(f)).get("host") or {}; return h if h.get("per_s") else None
def put(row, c, K, per_s, priced, x, src): r = out.setdefault(row, {}); k = f"{c}|{K}"; (k not in r or per_s > r[k]["per_s"]) and r.__setitem__(k, dict(per_s=per_s, priced=priced, B=x.get("B"), D=x.get("D"), opt=x.get("opt", ""), stay=x.get("stay", 0), src=src))
for c in "ML":
    for K in ("1", "16", "64"):
        v = S[c][K]
        for row, side, old in (("COMPASS's search, pipeline of products (S1)", "S1", "COMPASS's search, published (S1)"), ("the same as a pipeline of samples (S2)", "S2", "the same with one barrier per layer and sample (S2, estimate)")):
            x = v[side][0]; put(row, c, K, 1e6 / x["t"], False, x, "overlap"); o = OLD[old][f"{c}|{K}"]; put(row, c, K, o["per_s"], o["priced"], o, "plain")
        for row, side, old in (("MimarSinan", "ours", "MimarSinan"), ("MimarSinan with COMPASS's published partition and copies", "ours, COMPASS's published partition", "MimarSinan with COMPASS's published partition and copies"), ("MimarSinan with the greedy partition", "ours, greedy partition", "MimarSinan with the greedy partition")):
            for i, x in enumerate(v[side][:2 if side == "ours" else 1]):
                p = pr(f"{c}_{K}_{side}{i or ''}".replace(" ", "_")); put(row, c, K, p["per_s"] if p else 1e6 / x["t"], bool(p), x, "overlap"); chk = max(chk, abs(p["us"] / x["t"] - 1)) if p else chk
            o = OLD[old][f"{c}|{K}"]; put(row, c, K, o["per_s"], o["priced"], o, "plain")
for c in "ML":
    f = PB / f"out/ov/p2deep_{c}.json"
    if f.exists():
        for K, v in json.load(open(f)).items():
            for row, side in (("COMPASS's search, pipeline of products (S1)", "S1"), ("the same as a pipeline of samples (S2)", "S2")): put(row, c, K, 1e6 / v[side][0]["t"], False, v[side][0], "overlap")
            for i, x in enumerate(v["ours"][:2]):
                p = pr(f"{c}_{K}_deep{i or ''}")
                if p: put("MimarSinan", c, K, p["per_s"], True, x, "overlap"); chk = max(chk, abs(p["us"] / x["t"] - 1))
same = J("out/buf/p2same.json") if (PB / "out/buf/p2same.json").exists() else {}
for k, v in same.items(): put("the same as a pipeline of samples (S2)", *k.split("|"), v["declared_per_s"], False, {}, "overlap")
pub = {k: max(out["COMPASS's search, pipeline of products (S1)"][k]["per_s"], out["the same as a pipeline of samples (S2)"][k]["per_s"]) for k in out["MimarSinan"]}; f = {b: {k: out["MimarSinan"][k]["per_s"] / v for k, v in d.items()} for b, d in (("S1", {k: x["per_s"] for k, x in out["COMPASS's search, pipeline of products (S1)"].items()}), ("published, best", pub))}
json.dump(dict(rows=out, factor=f, largest_difference_counter=chk, every_sample_with_our_rule_for_writes={k: v["per_s"] for k, v in same.items()}), open(PB / "out/ov/p2_table.json", "w"), indent=0)
for r, v in out.items(): print(f"{r:62s}", "  ".join(f"{x['per_s']:7.0f}{'' if x['priced'] else 'e'}{'s' if x['stay'] else ''}" for x in v.values()))
for b, v in f.items(): print("factor over", b, [round(x, 2) for x in v.values()]);
print("counter against toolchain", chk)
