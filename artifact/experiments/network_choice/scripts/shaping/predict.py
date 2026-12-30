""
import json, numpy as np, shape as S, widths, itertools
A = json.load(open("records/refinement/barrier_elimination/out/accuracy.json")); N = list(A)
X = {a: (S.weights(a[:3], widths.channels(widths.width_of(a[4:]))), S.macs(a[:3], widths.channels(widths.width_of(a[4:]))), {"R10": 10, "R18": 18, "R34": 34}[a[:3]], widths.channels(widths.width_of(a[4:]))) for a in N}
NINE = ["R10-k097", "R34-k044", "R10-s128_224_256_256", "R18-s64_128_128_256", "R34-s64_64_128_128", "R10-s56_128_256_384", "R18-s24_48_192_256", "R34-s24_24_24_256", "R18-w050"]
rank = lambda v: np.argsort(np.argsort(v)); sp = lambda x, y: np.corrcoef(rank(x), rank(y))[0, 1]
for a in sorted(N, key=lambda a: -A[a]): print(f"{a:24s} {A[a]:.2f} weights {X[a][0] / 1e6:.2f} M  MACs {X[a][1] / 1e6:.0f} M  {X[a][3]}", "*" if a in NINE else "")
for nm, G in (("nine", NINE), ("all", N)):
    y = [A[a] for a in G]; print(nm, "Spearman weights %.2f, MACs %.2f" % (sp([X[a][0] for a in G], y), sp([X[a][1] for a in G], y)))
F = {"weights": lambda a: [np.log(X[a][0])], "MACs": lambda a: [np.log(X[a][1])], "both": lambda a: [np.log(X[a][0]), np.log(X[a][1])], "both+depth": lambda a: [np.log(X[a][0]), np.log(X[a][1]), np.log(X[a][2])], "both+depth+sq": lambda a: [np.log(X[a][0]), np.log(X[a][1]), np.log(X[a][2]), np.log(X[a][0])**2], "stages+depth": lambda a: [*np.log(X[a][3]), np.log(X[a][2])],"stages+dummies": lambda a: [*np.log(X[a][3]), X[a][2]==18, X[a][2]==34],
     "err both+depth": lambda a: [np.log(X[a][0]), np.log(X[a][1]), np.log(X[a][2])]}
for f, h in F.items():
    for nm, G in (("all", N), ("above 64", [a for a in N if A[a] > 64])):
        M = np.array([h(a) + [1] for a in G], float); y = np.array([A[a] for a in G]); t = (lambda v: v) if not f.startswith("err") else (lambda v: np.log(100 - v)); inv = (lambda v: v) if not f.startswith("err") else (lambda v: 100 - np.exp(v))
        x, *_ = np.linalg.lstsq(M, t(y), rcond=None); loo = []
        for i in range(len(G)): k = np.arange(len(G)) != i; z, *_ = np.linalg.lstsq(M[k], t(y[k]), rcond=None); loo.append(inv(M[i] @ z) - y[i])
        print(f"{f:16s} {nm:9s} n {len(G)} fit rms {np.sqrt(np.mean((inv(M @ x) - y) ** 2)):.2f} leave-one-out rms {np.sqrt(np.mean(np.square(loo))):.2f} max {max(map(abs, loo)):.2f} Spearman {sp(M @ x * (1 if not f.startswith('err') else -1), y):.2f}", x.round(3))
