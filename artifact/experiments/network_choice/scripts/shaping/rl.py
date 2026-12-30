""
import ctypes, pickle, numpy as np, shape as S, plan as P
from pathlib import Path
F = P.F; L = ctypes.CDLL(str(F / "scripts/librl.so")); L.glive.restype = ctypes.c_int; ptr = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t)); I = ctypes.c_int
TC, TB, TW, TS = P.TC, P.TB, 1 / 2912, 2 / 9 * 1e-3; _H, _R = {}, {}
def graph(d, npool):
    ""
    if (d, npool) not in _H:
        key, pp, pi, cls, nk = P.graph(d, npool); n = len(key); lv = np.zeros(n, np.int32)
        for i in range(n): lv[i] = max((lv[q] for q in pi[pp[i]:pp[i + 1]]), default=-1) + 1
        klv = np.zeros(nk, np.int32); klv[key] = lv
        last = np.full(n, -1);
        for i in range(n):
            for q in pi[pp[i]:pp[i + 1]]: last[q] = max(last[q], lv[i])
        _H[d, npool] = dict(key=key, pp=pp, pi=pi, cls=cls, nk=nk, lv=lv, klv=klv, last=last, n=np.bincount(key), top=int(lv.max()) + 1)
    return _H[d, npool]
_G = {}
def group(d, npool, a, b):
    ""
    if (d, npool, a, b) not in _G:
        g = graph(d, npool); m = np.flatnonzero((g["lv"] >= a) & (g["lv"] < b)); pos = np.full(len(g["key"]), -1); pos[m] = np.arange(len(m)); ks = np.unique(g["key"][m]); kid = np.full(g["nk"], -1); kid[ks] = np.arange(len(ks)); pp, pi, xp, xi, out = [0], [], [0], [], {}
        for i in m:
            for q in g["pi"][g["pp"][i]:g["pp"][i + 1]]:
                if pos[q] >= 0: pi.append(pos[q])
                else: xi.append(out.setdefault(q, len(out)))
            pp.append(len(pi)); xp.append(len(xi))
        ext = (g["last"][m] >= b).astype(np.int32); xc = g["cls"][list(out)] if out else np.zeros(1, np.int64); A = lambda v: np.ascontiguousarray(np.array(v, np.int32)) if len(v) else np.zeros(1, np.int32)
        cross = np.bincount(g["cls"][m][ext > 0], minlength=5) + (np.bincount(xc, minlength=5) if out else 0)
        _G[d, npool, a, b] = dict(n=len(m), key=A(kid[g["key"][m]]), pp=A(pp), pi=A(pi), cls=A(g["cls"][m]), ext=A(ext), nx=len(out), xp=A(xp), xi=A(xi), xc=A(xc), ks=ks, cnt=g["n"][ks], cross=cross)
    return _G[d, npool, a, b]
def run(d, npool, a, b, c, D, B, maxv=6000):
    g = group(d, npool, a, b); o = (ctypes.c_long * 2)(); lv = np.zeros((maxv, 5), np.int32); f = lambda x: ptr(x, I); m = L.glive(g["n"], f(g["key"]), f(g["pp"]), f(g["pi"]), len(g["ks"]), f(np.array(c, np.int32)), D, B, f(g["cls"]), f(g["ext"]), g["nx"], f(g["xp"]), f(g["xi"]), f(g["xc"]), o, f(lv), maxv); assert m >= 0
    return o[0], o[1], lv[:m].copy()
