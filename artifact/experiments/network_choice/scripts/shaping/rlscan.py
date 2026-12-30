""
import sys, pickle, time, multiprocessing as mp, shape as S, plan as P; from rleval import Eval
d = sys.argv[1]; CUT = 115.0
def tuples():
    for a in range(8, 609, 8):
        for b in range(a, min(2 * a, 608) + 1, 8):
            lb = P.lane(d, (a, b, b, b)) + P.LINK
            if lb > CUT: break
            for c in range(b, min(2 * b, 608) + 1, 8):
                for e in range(c, min(2 * c, 608) + 1, 8):
                    ch = (a, b, c, e)
                    if S.weights(d, ch) / 2 * P.TB * 0 + S.weights(d, ch) / 2 / 2912 / 64 + P.lane(d, ch) + P.LINK > CUT: break
                    if S.cores(d, ch) > 242: yield ch
def job(part):
    r = []
    for ch in part:
        v = EV(ch)
        if v and v[0] <= CUT: r.append((ch, S.weights(d, ch), S.macs(d, ch), S.cores(d, ch), v))
    return len(part), r
if __name__ == "__main__":
    t0 = time.time(); T = list(tuples()); print(d, len(T), "tuples", round(time.time() - t0), "s", flush=True); EV = Eval(d); parts = [T[i:i + 400] for i in range(0, len(T), 400)]; R = []; n = 0
    with mp.get_context("fork").Pool(int(sys.argv[2])) as p:
        for k, (m, r) in enumerate(p.imap_unordered(job, parts)): n += m; R += r; k % 100 == 0 and print(k, len(parts), len(R), round(time.time() - t0), flush=True)
    pickle.dump(R, open(sys.argv[3], "wb")); print(d, n, "tuples", len(R), "at most", CUT, "us", round(time.time() - t0), "s")
