""
import ctypes, pickle, numpy as np, shape as S
from pathlib import Path
F = Path("records/refinement/network_choice"); R = Path("records/revision"); L = ctypes.CDLL(str(F / "scripts/liblive.so")); IP = ctypes.POINTER(ctypes.c_int); ip = lambda a: a.ctypes.data_as(IP)
TC, TB, LINK, LIM, NC = 8 / 91, .465, 2.2791052240000003, 40960, 242; LANE = {"R10": (4096, 768, 192, 49), "R18": (7168, 1536, 384, 97), "R34": (10240, 3072, 1152, 145)}
lane = lambda d, ch: sum(a * c for a, c in zip(LANE[d], ch)) / 244 / 842.034368
_G = {}
def graph(d, npool):
    ""
    if (d, npool) not in _G:
        z = pickle.load(open(R / f"priced_results/out_rc3/struct/{d}-w050.pkl", "rb")); sp, ks, pr = z["specs"], z["keys"], z["prod"]; lv = [int(x.latency_tag or 0) for x in sp]; top = sorted(set(lv)); body = [i for i in range(len(sp)) if lv[i] < top[-2]]
        order = [i for l in top[:-2] for i in body if lv[i] == l]; pos = {i: k for k, i in enumerate(order)}; names = list(dict.fromkeys(ks[i] for i in order)); kid = {k: j for j, k in enumerate(names)}
        key = [kid[ks[i]] for i in order]; prod = [[pos[q] for q in pr[i]] for i in order]; cls = [{1024: 0, 256: 1, 64: 2, 16: 3}[sum(1 for x in key if x == k)] for k in range(len(names))]; cls = [cls[k] for k in key]; last = [pos[i] for i in order if lv[i] == top[-3]]
        part = npool < 0; m = abs(npool) + part; first = len(order); key += [len(names)] * (m - part) + [len(names) + 1] * part; prod += [list(last)] * m; cls += [4] * m; pools = list(range(first, first + m)); nk = len(names) + 1 + part; key += [nk, nk + 1]; prod += [pools, pools]; cls += [4, 4]
        pp = np.cumsum([0] + [len(p) for p in prod]).astype(np.int32); _G[d, npool] = (np.array(key, np.int32), pp, np.array([q for p in prod for q in p], np.int32), np.array(cls, np.int32), nk + 2)
    return _G[d, npool]
_C = {}
def run(d, npool, c, D, B, maxv=4096):
    ""
    k = (d, npool, c, D, B)
    if k not in _C:
        key, pp, pi, cls, nk = graph(d, npool); o = (ctypes.c_long * 2)(); lv = np.zeros((maxv, 5), np.int32); m = L.live(len(key), ip(key), ip(pp), ip(pi), nk, ip(np.array(c, np.int32)), D, B, ip(cls), o, ip(lv), maxv); assert m >= 0; _C[k] = (o[0], o[1], lv[:m].copy())
    return _C[k]
pools = lambda ch: ch[3] // 16 * (-1 if ch[3] % 16 else 1)
peak = lambda ch, lv: float((lv @ np.array([*ch, 16])).max()) / 2 if len(lv) else 0.0
def time_of(d, ch, c, D, B):
    p, e, lv = run(d, pools(ch), c, D, B); return (p * TC + (e - 1) * TB) / B + lane(d, ch) + LINK, peak(ch, lv)
