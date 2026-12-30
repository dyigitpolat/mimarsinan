""
import json, numpy as np, shape as S, widths
A = json.load(open("records/refinement/barrier_elimination/out/accuracy.json")); DP = {"R10": 10, "R18": 18, "R34": 34}
f = lambda d, ch: [np.log(S.weights(d, ch)), np.log(S.macs(d, ch)), np.log(DP[d]), 1]
X = np.array([f(a[:3], widths.channels(widths.width_of(a[4:]))) for a in A]); y = np.log(100 - np.array(list(A.values()))); C = np.linalg.lstsq(X, y, rcond=None)[0]
pred = lambda d, ch: 100 - np.exp(np.array(f(d, ch)) @ C)
