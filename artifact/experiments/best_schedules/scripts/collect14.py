""
import json, glob, hashlib, os, sys, functools; from pathlib import Path
PB = Path("records/refinement/best_schedules"); (PB / "out/p14").mkdir(parents=True, exist_ok=True); h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:12]; BARS = (0, 10, 30, 60, 113, 200, 300, 380, 465, 550, 700, 1000, 1400, 2000)
pid14 = lambda N, K, k: f"N{N}_K{K}_" + h([N, K, k])
NS = (19, 20, 24, 32, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 242, 280, 320, 400, 480, 560, 640, 740)
load = functools.lru_cache(None)(lambda f: json.load(open(PB / f)))
def items(q): return [x for v in (q or {}).values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, dict) and "keys" in x]
def sources(N, K, new=True, old=True):
    ""
    for b in BARS if K == 64 and N in (242, 740) else (465,):
        files = [] if not old else [("out/sel_b.json" if b == 465 else f"out/bar/w100x_{b}.json")] + (["out/sel_fine.json"] if b == 465 else [])
        for f in files:
            for r in load(f)["rows"]:
                if r["N"] == N and str(K) in r["K"]:
                    for x in (r["K"][str(K)].get("S2") or {}).values(): yield "plain", "S2", b, x
                    for s in ("ours|ext", "one load|ext", "ours, no layer stays|ext", "exact partition|lit"):
                        for x in items(r["K"][str(K)].get(s)): yield "plain", "S1" if s.endswith("lit") else "ours", b, x
        for f in [] if not old else ["out/ov/p1.json", "out/ov/w7/p1.json"] if b == 465 else [f"out/ov/bar/w100_{b}.json"]:
            for r in load(f)["rows"]:
                if r["N"] == N and str(K) in r["K"]:
                    for s in ("ours", "S1", "S2"):
                        for x in (r["K"][str(K)].get(s) or {}).values(): yield "ov", s, b, x
        if new:
            for f in (PB / f"out/deep/R18-w100_{N}_{K}_{b}.json",):
                if f.exists():
                    for x in items(json.load(open(f))["plans"]): yield "plain", "ours", b, x
            f = PB / f"out/s2cand/R18-w100_{N}_{K}_{b}.json"
            if f.exists():
                for L_ in json.load(open(f)).values():
                    for x in L_: yield "ov", "S2", b, x
            for f in (PB / f"out/ovdeep/R18-w100_{N}_{K}_{b}.json",):
                if not f.exists(): continue
                for s, q in json.load(open(f))["sides"].items():
                    for L_ in q.values():
                        for x in L_: yield "ov", s, b, x
if __name__ == "__main__":
    J = dict(plain={}, ov={}); new = sys.argv[1] == "1"
    for N, K in [(N, K) for N in NS for K in (64, 1)]:
        S = list(sources(N, K, new, N in (242, 740)))
        if N not in (242, 740):
            Q = []
            for kd in ("plain", "ov"):
                Y = [y for y in S if y[0] == kd and y[1] == "ours"]
                for m in (lambda y: y[3]["t"], lambda y: y[3]["e"], lambda y: y[3]["t"] * y[3]["e"]): Q += sorted(Y, key=m)[:2]
            S = Q
        for kind, s, b, x in S:
            if "keys" not in x or (kind == "ov" and (s != "ours" or x.get("D", 1) < 2)): continue
            i = pid14(N, K, x["keys"]); J[kind][i] = dict(id=i, arch="R18-w100", N=N, keys=x["keys"], ks=[K], **({} if K == 64 and N in (242, 740) else dict(bars=[465])))
    for k, q in J.items(): left = [j for j in q.values() if not (PB / f"out/p14/{k}/{j['id']}.json").exists()]; (PB / f"out/p14/jobs_{k}.json").write_text(json.dumps(list(q.values()))); print(k, len(q), "left", len(left), {c: sum(j["id"].startswith(c) for j in q.values()) for c in ("N740_K64", "N242_K64")})
