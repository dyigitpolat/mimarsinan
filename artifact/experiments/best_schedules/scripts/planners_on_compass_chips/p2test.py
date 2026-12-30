from p2lib import *
n = bench_net(256); print("levels", n.nl, "segments", n.seg, "tiles", n.level_tiles, "joins", n.joins)
S = "records/revision/throughput/f4/out/run/rows/"
for chip in "ML":
    for K in (1, 16, 64):
        P = json.load(open(f"{S}plan_r18_{chip}_{K}.json"))
        for pl in ("layerwise", "greedy", "genetic", "stationary"):
            q = P["planners"][pl]; ends = q["ends"]; cop = q["declaration"]["layer_copies"]["copies"]; st = set(q["stationary"]); cut = [0] + [i + 1 for i in range(n.nl) if i in ends or i == n.nl - 1 or n.seg[i] != n.seg[i + 1]]; Q = I = 0; w = kept = 0.0
            for a, b in zip(cut, cut[1:]):
                g = n.group(a, b); c = tuple(min(cp, int(cop.get(str(nm), 1))) if nm is not None else 1 for nm, cp in zip(g["names"], g["cap"])); p, e, pk = n.run(a, b, c, 1, K); Q += p; I += e; kept += n.kept(a, b, 1); w += sum(float(x) * r for x, r, nm in zip(g["bytes1"], c, g["names"]) if nm not in st)
            pr = S + f"price_r18_{chip}_{K}_{pl}.json"; z = json.load(open(pr)); z = json.load(open(S + f"price_r18_{chip}_{K}_{z['same_as']}.json")) if "same_as" in z and z["same_as"] else z; h = z["readings"]["host"]; t = rate(n, K, K, 1, Q, I, w, kept); print(chip, K, pl, "passes", Q, q["passes"], "bytes", w, q["written_bytes"], "model", round(t, 3), round(q["us"], 3), "priced", round(h["us"], 3), "rest", round(h["us"] - t, 3), "kept", kept, h["carry_in"], h["carry_out"], flush=True)
