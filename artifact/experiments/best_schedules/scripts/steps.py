""
import select2
from select2 import *
PO.update(merged(sys.argv[1])); N = int(sys.argv[2]); K = 64; n = net("R18-w100", N); pool = PO[n.digest]; out = []
def plans(Bs, Ds, need, rule, stay, ones=False):
    P = []; b_ = []
    for B in Bs:
        for D in Ds:
            for mu in MUS:
                t = table(n, pool, N, B, D, K, mu, rule=rule, need=need)
                if not t: continue
                if ones: G = [(a, a + 1, (1,) * len(n.group(a, a + 1)["cap"])) for a in range(n.nl)]; P.append(Plan(n, N, K, B, D, G, ext="lit")); break
                r = dp(t, n.nl)
                if r: p = Plan(n, N, K, B, D, [(a, b, t[a, b][1]) for a, b in r[1]], ext="lit" if D == 1 else "ext"); P.append(p); b_.append((mu, p))
    if stay:
        for mu in (0.0, .6, 1e6):
            for p in sorted({(p.B, p.D): p for m, p in sorted(b_, key=lambda x: -J(mu, x[1].t, x[1].e))}.values(), key=lambda p: J(mu, p.t, p.e))[:4]: P += stationary(n, pool, N, K, p.B, p.D, mu)
    return P
single, any_ = (lambda a, b: b - a == 1), (lambda a, b: True)
S = [("One copy per kernel, layer by layer", "published", dict(Bs=(1,), Ds=(1,), need=single, rule=True, stay=False, ones=True)), ("+ layer copies", "published", dict(Bs=(1,), Ds=(1,), need=single, rule=True, stay=False)),
     ("+ layers share a load and run as a pipeline", "published", dict(Bs=(1,), Ds=(1,), need=any_, rule=True, stay=False)), ("+ overlapping inputs", "published", dict(Bs=BS, Ds=(1,), need=any_, rule=True, stay=False)),
     ("+ layers that stay on the chip", "ours", dict(Bs=BS, Ds=(1,), need=any_, rule=True, stay=True)), ("+ shared barriers", "ours", dict(Bs=BS, Ds=DS, need=any_, rule=True, stay=True)), ("+ copies beyond the rate rule", "ours", dict(Bs=BS, Ds=DS, need=any_, rule=False, stay=True))]
for name, who, kw in S:
    F = front(plans(**kw)); out.append(dict(step=name, origin=who, best={m: p.rec() for m, p in F.items()})); print(f"{name:46s} {who:10s}", {m: (round(p.t, 1), round(p.e, 1), f"B{p.B} D{p.D}", len(p.groups), round(p.passes), round(p.intervals)) for m, p in F.items()}, flush=True)
z = {p: s2(n, N, K, p) for p in ("layer", "greedy", "any")}
for p, q in z.items(): out.append(dict(step=f"pipeline of whole samples (S2, estimate): {p}", origin="published", best=q)); print("S2", p, {m: (round(float(r["t"]), 1), round(float(r["e"]), 1), round(float(r["passes"])), round(float(r["barriers"]), 1)) for m, r in q.items()})
Path(sys.argv[3]).write_text(json.dumps(out, default=float))
