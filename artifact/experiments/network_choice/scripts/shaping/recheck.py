""
import sys, json, pickle, time, multiprocessing as mp, fast, plan as P, shape as S, pick_nets as K
def allD(d, ch, c, B):
    r = [];
    for D in range(64, 0, -1):
        t, b = P.time_of(d, ch, c, D, B)
        if b <= P.LIM: r.append((t, D))
        if len(r) >= 6: break
    return min(r) if r else None
fast.bestD = allD
def job(a):
    if len(P._C) > 60000: P._C.clear()
    return a, fast.fastest(a[0], a[1], Bs=(16,))
if __name__ == "__main__":
    t0 = time.time(); R = {d: pickle.load(open(f"out/scan_{d}.pkl", "rb")) for d in ("R10", "R18", "R34")}; T = {(d, r[0]): r[4] for d in R for r in R[d]}; B = {}; seen = {}; lims = dict(W=(45, 58.4, 70, 85, 100), P=(45, 51.7, 58.4, 70, 77.5, 85, 100))
    with mp.Pool(int(sys.argv[1])) as pool:
        while True:
            todo = set(); pick = {}
            for d in R:
                for rule in "WP":
                    rk = sorted(R[d], key=lambda r: (-K.key[rule](r), r[0]))
                    for lim in lims[rule]:
                        for r in rk:
                            k = (d, r[0]); t = T[k]
                            if t and t[0] <= lim: pick[d, rule, lim] = r[0]; break
                            if k not in seen and t and t[0] <= 1.08 * lim: todo.add(k)
            print("to search again", len(todo), round(time.time() - t0), "s", flush=True)
            if not todo: break
            for k, v in pool.imap_unordered(job, sorted(todo, key=lambda k: k[1][::-1]), chunksize=4):
                seen[k] = (T[k][0], v and v[0])
                if v and v[0] < T[k][0]: T[k] = v
    out = []
    for (d, rule, lim), ch in pick.items(): t = T[d, ch]; out.append(dict(depth=d, rule=rule, limit=lim, channels=ch, weights=S.weights(d, ch), macs=S.macs(d, ch), cores_one_copy=S.cores(d, ch), time_us=t[0], B=t[1], D=t[2], copies=t[3])); print(d, rule, lim, ch, round(S.weights(d, ch) / 1e6, 3), round(S.macs(d, ch) / 1e6), S.cores(d, ch), round(t[0], 2), t[1:3])
    g = [(a - b) / a for a, b in seen.values() if b]; print("searched", len(seen), "largest gain", max(g, default=0), "gains above 0.1%", sum(x > .001 for x in g)); json.dump(dict(picks=out, searched_again=len(seen), largest_gain=max(g, default=0)), open(sys.argv[2], "w"), indent=1)
