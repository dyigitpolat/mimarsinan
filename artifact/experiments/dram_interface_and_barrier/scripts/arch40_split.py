""
import sys, time, pickle, multiprocessing as mp
from fastplan import *
from search import search, LAMS
N, EV, NW, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; A = "R18-w100"; NET = {}
import pickle as _p, os as _o, fastplan as _f
_real = open
class Net(Net):
    def __init__(s, *a, **k):
        _f.open = lambda f, m="r": _real(_o.environ["STRUCT"], m) if "struct_" in str(f) else _real(f, m); super().__init__(*a, **k); del _f.open
def net():
    if N not in NET: NET[N] = Net(A, cores=N)
    return NET[N]
def waves(n): return [l for l in n.levels if all(n.keys[i] is not None for i in n.by[l])]
def task(ls):
    n = net(); r = {}; c = 0; t = time.time()
    r[None], k = search(n, ls, N, None, 1, EV); c += k
    for buf in (32768, 40960):
        if any(v[1] > buf for v in r[None].values()): r[buf], k = search(n, ls, N, buf, 1, EV); c += k
        else: r[buf] = r[None]
    fc = n.fill(ls); p_, pk = n.run(ls, fc, 1); g = n.group(ls); f = (fc, (p_, pk / 2, float((g["cells"] * np.array(fc)).sum()) / 2, n.tiles(ls, fc))); n.pc.clear()
    return ls, r, f, c, time.time() - t
if __name__ == "__main__":
    t0 = time.time(); n = net(); wl = waves(n); T = []
    for i in range(len(wl)):
        for j in range(i + 1, len(wl) + 1):
            ls = tuple(wl[i:j]); g = n.group(ls)
            if float(g["cells"].sum()) / 16384 > N or n.tiles(ls, [1] * g["nk"]) is None: break
            T.append(ls)
    T.sort(key=lambda ls: -sum(len(n.by[l]) for l in ls)); R = {}; cpu = 0; ev = 0; miss = [l for l in wl if (l,) not in T]
    with mp.Pool(NW) as p:
        for ls, r, f, c, w in p.imap_unordered(task, T, chunksize=1): R[ls, "group"] = dict(arch=r, fill=f, evals=c); cpu += w; ev += c
    pickle.dump(dict(evals=EV, B=1, N=N, groups=R, levels_that_do_not_fit=miss), open(OUT, "wb")); print("N", N, "ranges", len(T), "levels that do not fit", miss, "evaluations", ev, "wall", round(time.time() - t0), "cpu", round(cpu), flush=True)
