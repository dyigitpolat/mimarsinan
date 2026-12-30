""
import sys; sys.argv = [sys.argv[0], "none"]
from ovfinal import *
import glob
S = {}
def see(a, N, K, x, b, tag):
    i = f"{a}_N{N}_b{b}_" + h([a, N, x["keys"], b]); f = PB / f"out/ov/price/{i}.json"
    if f.exists():
        q = json.load(open(f)).get("k", {}).get(str(K))
        if q: S.setdefault(tag, {})[i, K] = (q, x, a)
def walk(a, rows, b, tag):
    for r in rows:
        for K, q in r["K"].items():
            for x in (q.get("ours") or {}).values():
                if isinstance(x, dict) and "keys" in x: see(a, r["N"], int(K), x, b, tag)
walk("R18-w100", J("out/ov/p1.json")["rows"], 465, "full width"); walk("R18-w100", J("out/ov/w7/p1.json")["rows"], 465, "full width")
for b in (0, 10, 113, 200, 2000): walk("R18-w100", J(f"out/ov/bar/w100_{b}.json")["rows"], b, "full width")
for f in glob.glob(str(PB / "out/ov/nets3/*.json")): n = Path(f).stem; a, b = n.rsplit("_", 1); walk(a, json.load(open(f))["rows"], int(b), "39 networks")
for f in glob.glob(str(PB / "out/ov/cd/*.json")): walk(Path(f).stem, json.load(open(f))["rows"], 465, "co-design")
first = next(iter(next(iter(S.values())).values())); print("price keys", first[0] if len(str(first[0])) < 600 else list(first[0]))
tk, ek = [k for k in first[0] if k.startswith("t")][:1], [k for k in first[0] if k.startswith("e")][:1]; print(tk, ek)
for tag, d in S.items():
    for nm, k, c in (("time", tk[0], "t"), ("energy", ek[0], "e")): v = sorted((q[k] / x[c], a) for q, x, a in d.values()); print(tag, nm, len(v), "price over closed form: least", v[0], "median", round(v[len(v) // 2][0], 4), "greatest", v[-1], "above 1.01:", sum(y > 1.01 for y, _ in v))
print("full width, worst:")
for (i, K), (q, x, a) in sorted(S["full width"].items(), key=lambda z: z[1][0]["energy_uJ"] / z[1][1]["e"])[:14]: print(i, "K", K, "opt", x.get("opt"), "B", x.get("B"), "D", x.get("D"), "groups", len(x["groups"]) if isinstance(x.get("groups"), list) else x.get("groups"), "loads", x.get("loads"), "e", round(x["e"], 2), "price", round(q["energy_uJ"], 2), "ratio", round(q["energy_uJ"] / x["e"], 4), "t", round(x["t"], 2), round(q["time_us"], 2))
A = {k: v for d in S.values() for k, v in d.items()}; r = sorted(q["energy_uJ"] / x["e"] for q, x, _ in A.values()); f = sorted(q["energy_uJ"] / x["e"] for (i, K), (q, x, a) in A.items() if a == "R18-w100" and K == 64); u = sorted(abs(q["time_us"] / x["t"] - 1) for q, x, _ in A.values())
print("distinct", len(A), "energy quantiles 10, 50, 90%", [round(r[int(len(r) * p)], 4) for p in (.1, .5, .9)], "greatest", round(r[-1], 4), "| full width batch 64", len(f), round(f[0], 4), round(f[-1], 4), "| time differences, last three", u[-3:])
