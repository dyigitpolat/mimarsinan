""
import sys, pickle, time, multiprocessing as mp, count as C, fast, plan as P, shape as S
d, nw, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def job(part):
    P._C.clear(); fast.pack._K.clear(); r = []
    for ch in part: r.append((ch, S.weights(d, ch), S.macs(d, ch), S.cores(d, ch), fast.fastest(d, ch)))
    return r
if __name__ == "__main__":
    T = [c for c in C.tuples(d) if S.weights(d, c) >= 2.2e6]; T.sort(key=lambda c: (c[3], c[2], c[1], c[0])); n = int(sys.argv[4]) if len(sys.argv) > 4 else 60; parts = [T[i:i + n] for i in range(0, len(T), n)]; t0 = time.time(); R = []
    if len(sys.argv) > 5: parts = parts[:: int(sys.argv[5])]
    with mp.Pool(nw) as p:
        for k, r in enumerate(p.imap_unordered(job, parts)):
            R += r
            if k % 20 == 0: print(k, len(parts), round(time.time() - t0), flush=True)
    pickle.dump(R, open(out, "wb")); print(d, len(R), "tuples", sum(1 for r in R if r[4]), "fit", round(time.time() - t0), "s")
