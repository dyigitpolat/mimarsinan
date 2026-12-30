import glob, pickle, json, random, re, sys, numpy as np
from net import *
import shape as S, widths
bad = 0; rows = {}; rnd = random.Random(1); files = sorted(glob.glob(str(R / "filling_networks/price/out/struct_*.pkl")) + glob.glob(str(R / "priced_results/out_rc3/struct/*.pkl"))); nt = 0; dif = {}
for f in files:
    a = re.sub("^struct_", "", Path(f).stem); d, c = a.split("-"); ch = widths.channels(widths.width_of(c)); n = Net(a, cores=100000); g = n.group(n.wl); L = S.layers(d, ch)
    mine = [(l[0], l[1], l[2], l[3]) for l in L]; tc = [(int(g["n"][i]), int(n.specs[t].input_count), int(n.specs[t].operand_axons), int(n.specs[t].output_count)) for i, t in enumerate(g["tpl"])]
    if mine != tc: bad += 1; print("differs", a, [x for x in zip(mine, tc) if x[0] != x[1]][:4], len(mine), len(tc))
    lo = pickle.load(open(f, "rb"))["lane_ops"]; rows.setdefault(d, []).append((ch, float(sum(lo.values()) if isinstance(lo, dict) else lo)))
    for t in range(6):
        c = tuple(1 if t == 0 or not l[5] else rnd.choice((1, 1, 2, 3)) for l in L); x, y = n.tiles(n.wl, c), S.cores(d, ch, c); nt += 1
        if x != y: dif.setdefault((x - y), []).append((a, t))
print(len(files), "structures,", bad, "with other layers;", nt, "allotments, packer minus sum of layers:", {k: (len(v), v[:3]) for k, v in dif.items()})
for d, r in rows.items():
    A = np.array([list(c) + [1] for c, _ in r], float); y = np.array([v for _, v in r]); x, *_ = np.linalg.lstsq(A, y, rcond=None); print(d, "lane ops =", x.round(4), "max error", abs(A @ x - y).max(), len(r))
