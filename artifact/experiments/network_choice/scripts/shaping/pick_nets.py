""
import sys, json, pickle, time, multiprocessing as mp, fast, count as C, shape as S, plan as P
LIMITS = {"W": (45, 58.4, 70, 85, 100), "P": (45, 51.7, 58.4, 70, 77.5, 85, 100)}; key = {"W": lambda r: r[1], "P": lambda r: r[1] * r[2]}
def again(a):
    d, ch = a
    if len(P._C) > 40000: P._C.clear()
    return a, fast.fastest(d, ch, Bs=(16, 8), starts=8, wide=True)
if __name__ == "__main__":
    t0 = time.time(); R = {d: pickle.load(open(f"out/scan_{d}.pkl", "rb")) for d in ("R10", "R18", "R34")}; T = {(d, r[0]): r[4] for d in R for r in R[d]}; seen = {}; rnd = 0
    B = {}
    with mp.Pool(int(sys.argv[1])) as pool:
        while True:
            todo = set(); pick = {}
            for d in R:
                for rule, lims in LIMITS.items():
                    rk = sorted(R[d], key=lambda r: (-key[rule](r), r[0]))
                    for lim in lims:
                        for r in rk:
                            k = (d, r[0]); t = T[k]
                            if t and t[0] <= lim: pick[d, rule, lim] = r[0]; break
                            if k in seen: continue
                            if k not in B: B[k] = C.bound(d, r[0])
                            if B[k] and B[k][0] <= lim and (t is None or t[0] <= 1.04 * lim): todo.add(k)
            print("round", rnd, "to search again", len(todo), round(time.time() - t0), "s", flush=True); rnd += 1
            if not todo: break
            for k, v in pool.imap_unordered(again, sorted(todo, key=lambda k: k[1][::-1]), chunksize=4):
                seen[k] = (T[k] and T[k][0], v and v[0])
                if v and (T[k] is None or v[0] < T[k][0]): T[k] = v
    out = []
    for (d, rule, lim), ch in pick.items(): t = T[d, ch]; out.append(dict(depth=d, rule=rule, limit=lim, channels=ch, weights=S.weights(d, ch), macs=S.macs(d, ch), cores_one_copy=S.cores(d, ch), time_us=t[0], B=t[1], D=t[2], copies=t[3])); print(d, rule, lim, ch, round(S.weights(d, ch) / 1e6, 3), round(S.macs(d, ch) / 1e6), S.cores(d, ch), round(t[0], 2), t[1:3], t[3])
    g = [(a - b) / a for a, b in seen.values() if a and b]; print("searched again", len(seen), "largest gain of the second search", max(g, default=0), "gains above 1%", sum(x > .01 for x in g), "newly fitting", sum(a is None and b is not None for a, b in seen.values()))
    json.dump(dict(picks=out, searched_again=len(seen), largest_gain=max(g, default=0)), open(sys.argv[2], "w"), indent=1)
