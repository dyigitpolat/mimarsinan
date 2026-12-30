""
import sys, time, numpy as np, multiprocessing as mp, rl, shape as S, plan as P
DS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32, 48); BS = (16, 8); BD = [(B, D) for B in BS for D in DS]; NP = tuple(range(8, 41, 4)); d = sys.argv[1]
def job(x):
    np_, a, b = x; g = rl.group(d, np_, a, b); top = rl.graph(d, np_)["top"]; pool = rl.graph(d, np_)["nk"] - 3; free = [k != pool for k in g["ks"]]; n = [int(v) for v in g["cnt"]]; Ts = sorted({-(-v // r) for v in set(n) for r in range(1, min(v, 200) + 1)}); fam = {}
    for T in Ts: fam.setdefault(tuple(min(v, -(-v // T)) if f else 1 for v, f in zip(n, free)), T)
    rows = []
    for c in fam:
        if sum(c) > 242 or max(c) > 200: continue
        for k, (B, D) in enumerate(BD):
            if D > 1 and k and False: continue
            p, e, lv = rl.run(d, np_, a, b, c, D, B); rows.append((c, k, p, e, lv.astype(np.int32)))
    return x, rows
if __name__ == "__main__":
    t0 = time.time(); g = rl.graph(d, 8); top, nk = g["top"], g["nk"]; todo = [(NP[0], a, b) for a in range(top) for b in range(a + 1, top - 1)] + [(q, a, b) for q in NP for a in range(top) for b in (top - 1, top) if b > a]; todo.sort(key=lambda x: x[1] - x[2]); RG, CP, BDI, PT, LP, LN, LV, X, PE = [], [], [], [], [], [], [], [], []; off = 0
    with mp.Pool(int(sys.argv[2])) as pool:
        res = dict(pool.imap_unordered(job, todo, chunksize=1))
    for i, x in enumerate(todo):
        gr = rl.group(d, *x); X.append((*x, int(gr["ks"][0]), int(gr["ks"][-1]) + 1, *gr["cross"]))
        for c, k, p, e, lv in sorted(res[x], key=lambda r: (r[1], r[2])):
            v = np.zeros(nk, np.uint8); v[gr["ks"]] = c; RG.append(i); CP.append(v); BDI.append(k); B = BD[k][0]; PT.append((p * rl.TC + e * rl.TB) / B); PE.append((p, e)); LP.append(off); LN.append(len(lv)); off += len(lv); LV.append(lv)
    assert all(np.array_equal(rl.group(d, *x)["ks"], np.arange(r[3], r[4])) for x, r in zip(todo, X))
    np.savez(sys.argv[3], groups=np.array(X, np.int32), rg=np.array(RG, np.int32), cp=np.array(CP, np.uint8), bd=np.array(BDI, np.int32), pt=np.array(PT, np.float32), pe=np.array(PE, np.float32), lp=np.array(LP, np.int64), ln=np.array(LN, np.int32), lv=np.concatenate(LV).astype(np.int32), BD=np.array(BD), top=top, nk=nk); print(d, len(todo), "groups", len(RG), "rows", off, "vectors", round(time.time() - t0), "s")
