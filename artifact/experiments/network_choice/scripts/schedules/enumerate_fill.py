""
import sys
from net import *
for a in sys.argv[1].split(","):
    n = Net(a); ls = n.wl; g = n.group(ls); cap = [int(x) if l is not None else 1 for x, l in zip(g["n"], g["layer"])]; seen = {(1,) * len(cap)}; todo = list(seen); full = True
    while todo:
        c = todo.pop()
        for i in range(len(c)):
            y = c[:i] + (c[i] + 1,) + c[i + 1:]
            if y[i] <= cap[i] and y not in seen and (t := n.tiles(ls, y)) is not None and t + n.own_tiles <= n.cores: seen.add(y); todo.append(y)
        if len(seen) > int(sys.argv[2]): full = False; break
    best = (9e9,)
    if full:
        for B in (1, 2, 4, 8, 16):
            for D in range(1, 65):
                for c in seen:
                    p, e, pk = n.run(ls, c, D, B, True)
                    if pk <= 40960: best = min(best, ((p / B + 1) * 8 / 91 + ((e + -(-B // D) - 1) / B) * .465, B, D, p / B + 1, e / B, pk, c))
    print(a, "tiles at one copy", n.tiles(ls, (1,) * len(cap)) + n.own_tiles, "allotments that fit", len(seen), "all" if full else "stopped", best)
