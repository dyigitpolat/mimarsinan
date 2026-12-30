""
import random, widths, shape as S, plan as P, rl, numpy as np
from net import *
rnd = random.Random(5); bad = n = 0
for a in ("R10-w100", "R18-w071", "R18-w100", "R34-w050", "R10-w071"):
    d = a[:3]; ch = widths.channels(widths.width_of(a[4:])); N = Net(a); np_ = P.pools(ch); g = rl.graph(d, np_); assert g["top"] == len(N.wl), (a, g["top"], len(N.wl)); w = np.array([*ch, 16])
    for _ in range(30):
        i = rnd.randrange(len(N.wl)); j = rnd.randrange(i + 1, len(N.wl) + 1); ls = N.wl[i:j]; q = N.group(ls); r = rl.group(d, np_, i, j); assert list(q["n"]) == list(r["cnt"]), (a, i, j, q["n"], r["cnt"]); c = tuple(1 if l is None else rnd.choice((1, 1, 2, 3, 5)) for l in q["layer"]); c = tuple(min(x, int(y)) for x, y in zip(c, q["n"])); D, B = rnd.choice((1, 2, 5, 9, 16)), rnd.choice((1, 4, 16))
        p, e, pk = N.run(ls, c, D, B); p2, e2, lv = rl.run(d, np_, i, j, c, D, B); pk2 = (lv @ w).max() / 2 if len(lv) else 0; x = q["out"] + q["into"]; x2 = float(r["cross"] @ w) / 2; n += 1
        if (p, e) != (p2, e2) or abs(pk - pk2) > 4 or abs(x - x2) > 4: bad += 1; print(a, i, j, c, D, B, (p, e, pk, x), (p2, e2, pk2, x2))
print(n, "groups,", bad, "differ")
