""
BLOCKS = {"R10": (1, 1, 1, 1), "R18": (2, 2, 2, 2), "R34": (3, 4, 6, 3)}; POS = (1024, 256, 64, 16)
up = lambda a, b: -(-a // b)
def layers(d, ch):
    ""
    L = [(1024, 27, 0, ch[0], 0, True)]; cin = ch[0]
    for s, (b, c) in enumerate(zip(BLOCKS[d], ch)):
        for k in range(b):
            L.append((POS[s], 9 * cin, 0, c, s, True))
            if k == 0 and s > 0: L.append((POS[s], cin, 0, c, s, True))
            L.append((POS[s], 9 * c + c, c, c, s, True)); cin = c
    q, r = divmod(ch[3], 16)
    L.append((q, 256, 0, 16, 3, False))
    if r: L.append((1, 16 * r, 0, r, 3, False))
    L += [(1, ch[3], 0, 64, 3, True), (1, ch[3], 0, 36, 3, True)]; return L
tiles = lambda l: up(l[1], 256) * up(l[3], 64)
cores = lambda d, ch, c=None: sum(tiles(l) * (c[i] if c else 1) for i, l in enumerate(layers(d, ch)))
weights = lambda d, ch: sum((l[1] - l[2]) * l[3] for l in layers(d, ch) if l[5])
macs = lambda d, ch: sum(l[0] * (l[1] - l[2]) * l[3] for l in layers(d, ch) if l[5])
