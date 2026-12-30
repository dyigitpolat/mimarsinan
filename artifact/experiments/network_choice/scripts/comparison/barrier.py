""
import sys, json, importlib.util
from pathlib import Path
F = Path(__file__).resolve().parents[1]; A = sys.argv[1].split(","); sys.argv = ["fronts.py", "x"]; s = importlib.util.spec_from_file_location("fr", F / "scripts/fronts.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); o = {}
P = lambda a, st: [p for p in (m.Q if any(q.arch == a and q.store == st for q in m.Q) else m.P2) if p.arch == a and p.store == st and p.K == 64 and p.N == 242]
for a in A:
    for M in ("R18-w071", "R18-w100"):
        o[f"{M} over {a}"] = {f"{b} ns": round(min(p.time(b, m.M.W0) for p in P(M, "one")) / min(p.time(b, m.M.W0) for p in P(a, "none")), 3) for b in (10, 100, 465, 1000, 2000)}; o[f"{M} over {a}"]["passes, barriers"] = [[round(x, 1) for x in (p.passes, p.barriers)] for p in (min(P(M, "one"), key=lambda p: p.t0), min(P(a, "none"), key=lambda p: p.t0))]
json.dump(o, open(F / "out/barrier.json", "w"), indent=1)
for k, v in o.items(): print(k, v)
