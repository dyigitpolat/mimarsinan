""
import ctypes, numpy as np, shape as S, plan as P, rl
from pathlib import Path
c_d, c_f, c_l, c_i, c_b = ctypes.c_double, ctypes.c_float, ctypes.c_long, ctypes.c_int, ctypes.c_ubyte; ptr = rl.ptr
rl.L.evalw.argtypes = [c_l] + [ctypes.POINTER(t) for t in (c_i, c_i, c_i, c_i, c_b)] + [c_i] + [ctypes.POINTER(t) for t in (c_f, c_l, c_i, c_i, c_i, c_d, c_i)] + [c_d, c_i, c_i] + [ctypes.POINTER(t) for t in (c_d, c_d, c_l)] + [c_i]; rl.L.evalw.restype = None
class Eval:
    def __init__(s, d, path=None):
        z = np.load(path or P.F / f"out/rl_{d}.npz"); s.d, s.top, s.nk = d, int(z["top"]), int(z["nk"]); s.z = {k: np.ascontiguousarray(z[k]) for k in ("groups", "rg", "cp", "bd", "pt", "lp", "ln", "lv")}; s.BD = [tuple(map(int, v)) for v in z["BD"]]; s.parts = {}
        G = s.z["groups"]; rows = s.z["rg"]
        for q in sorted(set(G[:, 0])):
            gi = np.flatnonzero((G[:, 0] == q) | (G[:, 2] < s.top - 1)); gi = np.array([g for g in gi if G[g, 2] < s.top - 1 or G[g, 0] == q]); m = np.isin(rows, gi); re = np.full(len(G), -1, np.int32); re[gi] = np.arange(len(gi)); s.parts[int(q)] = dict(G=G[gi], rg=re[rows[m]].astype(np.int32), cp=np.ascontiguousarray(s.z["cp"][m]), bd=s.z["bd"][m], pt=s.z["pt"][m], lp=s.z["lp"][m], ln=s.z["ln"][m], **({"pe": z["pe"][m]} if "pe" in z.files else {}))
    def __call__(s, ch, K=64, w=rl.TW, full=False, nc=242):
        q = min(40, max(8, 4 * S.up(S.up(ch[3], 16), 4))); p = s.parts[q]; L = [l for l in S.layers(s.d, ch)]; L = L[:s.nk - 3] + [(q, 256, 0, 16, 3, False)] + L[-2:]
        tl = np.array([S.tiles(l) for l in L], np.int32); cells = np.array([(l[1] - l[2]) * l[3] for l in L], float)
        if tl.max() > nc: return None
        G = p["G"]; ng, nb = len(G), len(s.BD); wd = np.array([*ch, 16], np.int32); xt = (G[:, 5:10] @ wd) / 2 * rl.TS; best = np.full((ng, nb), 1e30); arg = np.full((ng, nb), -1, np.int64); lo, hi = np.ascontiguousarray(G[:, 3]), np.ascontiguousarray(G[:, 4])
        rl.L.evalw(len(p["rg"]), ptr(p["rg"], c_i), ptr(p["bd"], c_i), ptr(lo, c_i), ptr(hi, c_i), ptr(p["cp"], c_b), s.nk, ptr(p["pt"], c_f), ptr(p["lp"], c_l), ptr(p["ln"], c_i), ptr(s.z["lv"], c_i), ptr(tl, c_i), ptr(cells, c_d), ptr(wd, c_i), w / K, nc, 2 * P.LIM, ptr(np.ascontiguousarray(xt), c_d), ptr(best, c_d), ptr(arg, c_l), nb)
        gi = {(int(g[1]), int(g[2])): i for i, g in enumerate(G)}; dp = np.full((s.top + 1, nb), 1e30); dp[0] = 0; bk = np.zeros((s.top + 1, nb), int)
        for j in range(1, s.top + 1):
            for i in range(j):
                if i == 0 and j == s.top: continue
                v = dp[i] + best[gi[i, j]]; m = v < dp[j]; dp[j][m] = v[m]; bk[j][m] = i
        t = dp[s.top] + P.lane(s.d, ch) + P.LINK - np.array([rl.TB / B for B, _ in s.BD]); k = int(t.argmin())
        if t[k] > 1e6: return None
        if not full: return float(t[k]), *s.BD[k]
        order = np.argsort(t)[:3]; out = []
        for k in order:
            sel = []; j = s.top
            while j: i = bk[j][k]; g = gi[i, j]; r = arg[g, k]; sel.append((i, j, tuple(int(x) for x in p["cp"][r][lo[g]:hi[g]]))); j = i
            out.append((float(t[k]), *s.BD[k], sel[::-1]))
        return out
