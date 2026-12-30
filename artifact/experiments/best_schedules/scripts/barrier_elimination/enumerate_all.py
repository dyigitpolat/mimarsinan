""
from net import *
for a in ("R10-s128_224_256_256", "R18-s64_128_128_256"):
    n = Net(a); ls = n.wl; g = n.group(ls); cap = [int(x) if l is not None else 1 for x, l in zip(g["n"], g["layer"])]; seen = {(1,) * len(cap)}; todo = list(seen); best = (9e9,)
    while todo:
        c = todo.pop()
        for i in range(len(c)):
            y = c[:i] + (c[i] + 1,) + c[i + 1:]
            if y[i] <= cap[i] and y not in seen and (t := n.tiles(ls, y)) is not None and t <= n.cores: seen.add(y); todo.append(y)
    for B in (1, 2, 4, 8, 16):
        for D in range(1, 65):
            for c in seen:
                p, e, pk = n.run(ls, c, D, B)
                if pk <= 40960: best = min(best, ((p * 8 / 91 + (e - 1) * .465) / B, B, D, p / B, (e - 1) / B, pk))
    print(a, "allotments that fit", len(seen), "fastest", best)
