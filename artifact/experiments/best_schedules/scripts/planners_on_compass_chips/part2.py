""
import json; from pathlib import Path
O = Path("records/refinement/best_schedules/out/p2"); S = json.load(open(O / "select.json")); same = json.load(open(O / "same.json")); OLD = "records/revision/throughput/f4/out/run/rows/"; REST = dict(M=550.859, L=545.04); PRINTED = {("M", 1): 263, ("M", 16): 883, ("M", 64): 1053, ("L", 1): 268, ("L", 16): 972, ("L", 64): 1263}; out = {}; chk = 0.0
def price(c, K, n):
    i = f"{c}_{K}_{n}"; f = O / f"price/{same.get(i, i)}.json"; m = S[f"{c}|{K}"].get(n)
    if f.exists():
        r = json.load(open(f))
        if r.get("host") and r["host"].get("us"): return dict(per_s=r["host"]["per_s"], us=r["host"]["us"], priced=True, B=m["B"], D=m["D"], passes=m["passes"], barriers=m["barriers"], stay=len(m["stay"]), model_us=m["model_us"] + REST[c])
        return dict(refused=str(r.get("refusal"))[:300])
    return m and dict(us=m["model_us"] + REST[c], per_s=1e6 / (m["model_us"] + REST[c]), priced=False, B=m.get("B"), D=m.get("D"), passes=m["passes"], barriers=m["barriers"], stay=len(m.get("stay") or []))
ROWS = (("Layer by layer, published", "layerwise_pub"), ("Greedy partition, published", "greedy_pub"), ("COMPASS's search, published (S1)", "genetic_pub"), ("the same with one barrier per layer and sample (S2, estimate)", "published S2 (estimate)"), ("Ours before the extensions, stationary layers", "stationary_pub"), ("MimarSinan with COMPASS's published partition and copies", "genetic_pub_ext"), ("MimarSinan with COMPASS's search", "MimarSinan with COMPASS's search"), ("MimarSinan with the greedy partition", "MimarSinan with the greedy partition"), ("MimarSinan, layer by layer", "MimarSinan layer by layer"), ("MimarSinan", "ours_ext"))
for nm, k in ROWS:
    out[nm] = {}
    for c in "ML":
        for K in (1, 16, 64):
            r = price(c, K, k)
            if r and not r["priced"] and k.endswith("_pub") and (old := json.load(open(f"{OLD}price_r18_{c}_{K}_{dict(layerwise_pub='layerwise', greedy_pub='greedy', genetic_pub='genetic', stationary_pub='stationary')[k]}.json"))): old = json.load(open(f"{OLD}price_r18_{c}_{K}_{old['same_as']}.json")) if "same_as" in old else old; h = old["readings"]["host"]; r.update(us=h["us"], per_s=h["per_s"], priced="archived price of the frozen tree")
            if r and r.get("priced") is True: chk = max(chk, abs(r["us"] / r["model_us"] - 1))
            out[nm][f"{c}|{K}"] = r
    print(f"{nm:62s}", "  ".join(f"{r['per_s']:7.0f}{'' if r['priced'] is True else '*' if r['priced'] else 'e'}" if r and "per_s" in r else str(r)[:20] for r in out[nm].values()))
for base in ("COMPASS's search, published (S1)", "the same with one barrier per layer and sample (S2, estimate)", "MimarSinan with COMPASS's search"): print("ours over", base, [round(out["MimarSinan"][k]["per_s"] / out[base][k]["per_s"], 3) for k in out[base]])
print("ours over the printed best seeds with cuts inside layers", [round(out["MimarSinan"][f"{c}|{K}"]["per_s"] / v, 3) for (c, K), v in PRINTED.items()], "| counter against toolchain, largest relative difference", chk)
json.dump(dict(rows=out, cuts_inside_layers_best_seed={f"{c}|{K}": v for (c, K), v in PRINTED.items()}, genetic={k: {a: v["MimarSinan with COMPASS's search"].get(a) for a in ("exact_same_rule_us", "seeds_us", "model_us")} for k, v in S.items()}, largest_difference_counter=chk), open(O / "table.json", "w"), indent=0)
