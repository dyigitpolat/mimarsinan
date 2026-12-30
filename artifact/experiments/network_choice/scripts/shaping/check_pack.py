import glob, re, random, time, widths, pack, shape as S
from net import *
rnd = random.Random(2); n = bad = share = 0; tm = 0
for f in sorted(glob.glob(str(R / "filling_networks/price/out/struct_*.pkl"))):
    a = re.sub("^struct_", "", Path(f).stem); d, w = a.split("-"); ch = widths.channels(widths.width_of(w)); N = Net(a, cores=242); L = S.layers(d, ch)
    for t in range(12):
        c = tuple(1 if t == 0 or not l[5] or rnd.random() < .6 else rnd.choice((1, 2, 3, 4)) for l in L); s = S.cores(d, ch, c)
        if s > 256: continue
        x = N.tiles(N.wl, c); t0 = time.time(); y = pack.cores(d, ch, c); tm += time.time() - t0; n += 1; bad += x != y; share += (y or 999) < s
        if x != y and bad < 5: print(a, c, x, y, s)
print(n, "layouts,", bad, "differ from the packer on the extracted network,", share, "share cores; ms per call", round(1e3 * tm / max(n, 1), 2))
