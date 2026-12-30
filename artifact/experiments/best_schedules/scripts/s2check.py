""
from pick2 import *
n = net("R18-w100", 242); r = s2(n, 242, 64)["time"]
for a, b, c in r["groups"]:
    if c is None: continue
    for C, br, S, items, cross in s2_group(n, 242, a, b, tuple(c))[:1]:
        for B in (1, 4, 16): p, e, pk = n.run(a, b, tuple(c), C, B); print((a, b), "cycle", C, "stages", S, "B", B, "intervals", e, "expected", B + S - 1, "passes", p, "at most", C * (B + S - 1), "waiting values (KB)", round(pk / 1024, 1))
