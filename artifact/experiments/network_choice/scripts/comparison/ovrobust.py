""
import sys; from robust import *; from ovtwo import OP, JOBS, ch, row, best as _b
BY = {f: (int(s / w + 1e-6), int(s / (2 / 9) + 1e-6)) for _b_, f, s, w in POINTS}; RD = F / "out/overlap/rob"
def job(j, f, pts, tag, B): k = dict(j["keys"]); (k.update(write_bytes_beside_pass=BY[f][0], transfer_bytes_beside_pass=BY[f][1]) if "write_bytes_beside_pass" in k else None); k["max_schedule_passes"] = 131072; return dict(id=f"{tag}_{j['id']}_{f}", arch=j["arch"], side="rewrite", keys=k, B=B, points=pts, ks=[64], N=242)
def nominal(a): c = ch(a, "reload")[0]; old = {x["id"]: x for z in list((SHD / "out/b40").glob("j_*.json")) + list((F / "out/b40").glob("j_*.json")) for x in json.load(open(z))} if not c["overlap"] else JOBS; return old[c["plan"]], c["B"]
if __name__ == "__main__" and sys.argv[1] == "jobs":
    O = []
    for a in sys.argv[3].split(","):
        j, B = nominal(a)
        for f in (91, 182, 455): O.append(job(j, f, [[s, b, w] for b, g, s, w in POINTS if g == f], "fix", B))
        for b, f, s, w in POINTS:
            q = RD / f"{b}_{f}/jobs_{a}_N242.json"
            if q.exists(): O += [job(x, f, [[s, b, w]], f"re{b}", x["B"]) for x in json.load(open(q))[:3]]
    json.dump(O, open(sys.argv[2], "w"), indent=0); print(len(O), "plans", sum(len(o["points"]) for o in O), "prices")
def times():
    T = {}
    for z in (RD / "price").glob("*.json"):
        q = json.loads(z.read_text()); tag = q["id"].split("_")[0]
        for k, v in (q.get("k") or {}).items():
            if v.get("t_us"): st, bar, w = map(float, k.split("|")[1].split("@")[1:]); f = min((91, 182, 455), key=lambda g: abs(8e3 / g - st)); T.setdefault((q["arch"], "fixed" if tag == "fix" else "again", int(round(bar)), f), []).append(v["t_us"][1])
    return {k: min(v) for k, v in T.items()}
if __name__ == "__main__" and sys.argv[1] == "collect":
    T = times(); O = json.load(open(F / "out/reopt.json")); fx = {a: best(a, "single") for a in members("single")}; PK = json.load(open(F / "picks_overlap.json")); R = {}
    for v in "AB":
        for mode in ("fixed", "again"):
            for b, f, s, w in POINTS:
                S = {a: at(p, s, b, w) for a, p in fx.items()}
                if mode == "again": S = {a: min(t, O.get(f"single|{a}", {}).get(f"{b}|{f}", (9e9,))[0]) for a, t in S.items()}
                L = []
                for l in LIM:
                    r = PK[f"{v}|{l}"]["pick"]; t = min(T[r, "fixed", b, f], T.get((r, "again", b, f), 9e9) if mode == "again" else 9e9); c = [a for a, x in S.items() if x <= t + 1e-9]; q = min(c, key=lambda a: (-A0[a], S[a])); s0 = PK[f"single|{l}"]["pick"]; d = dict(limit=l, reload=name(r), time_us=round(t, 2), opponent=name(q), opponent_time_us=round(S[q], 2), seed0_pp=round((A0[r] - A0[q]) / 50, 2), declared_partner=name(s0), pair_time_ratio=round(t / S[s0], 3), five_seeds={k: round(x, 2) for k, x in pr(C5[r], C5[q]).items() if k in ("mean_pp", "sd_pp", "lower_pp")} if r in C5 and q in C5 else None)
                    c5 = [a for a in c if a in C5]; q5 = max(c5, key=lambda a: sum(C5[a])); d["best_five_seed_mean"] = dict(network=name(q5), **{k: round(x, 2) for k, x in pr(C5[r], C5[q5]).items() if k in ("mean_pp", "sd_pp", "lower_pp")}); L.append(d)
                R[f"{v}|{mode}|barrier {b} ns, {f} MHz"] = L
    json.dump(R, open(F / "out/robust_overlap.json", "w"), indent=1); show(R)
