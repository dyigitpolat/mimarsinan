""
import sys, itertools, multiprocessing as mp, time, plan as P, shape as S, pack, widths
a = sys.argv[1]; d = a[:3]; ch = widths.channels(widths.width_of(a[4:])); best = float(sys.argv[2]); L = S.layers(d, ch); t = [S.tiles(l) for l in L]; base = P.lane(d, ch) + P.LINK
need = [S.up(l[0], int((best - base) / P.TC + 1e-6)) if l[5] else 1 for l in L]
def allot():
    ""
    out = []; n = len(L); left = 242 + 12 - sum(x * y for x, y in zip(t, need))
    def rec(i, c, left):
        if i == n: out.append(tuple(c)); return
        k = need[i]
        while True:
            rec(i + 1, c + [k], left - (k - need[i]) * t[i]); k += 1
            if not L[i][5] or k > L[i][0] or (k - need[i]) * t[i] > left or k > CAP: break
    rec(0, [], left); return out
CAP = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 10 ** 6
def job(cs):
    r = (9e9,)
    for c in cs:
        if not pack.fits(d, ch, c): continue
        for D in range(64, 3, -1):
            x, b = P.time_of(d, ch, c, D, 16)
            if b <= P.LIM and x < r[0]: r = (x, D, b, c)
        P._C.clear()
    return r
if __name__ == "__main__":
    A = allot(); print(a, "least copies", need, "cores", sum(x * y for x, y in zip(t, need)), "allotments", len(A), flush=True)
    if "count" in sys.argv: sys.exit()
    t0 = time.time()
    with mp.Pool(int(sys.argv[3])) as p: r = min(p.imap_unordered(job, [A[i::2000] for i in range(min(2000, len(A)))]))
    print(a, "fastest of all", r, "against", best, "wall", round(time.time() - t0))
