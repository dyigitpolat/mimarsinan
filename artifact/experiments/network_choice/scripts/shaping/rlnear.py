import pickle
SLOTS = [("R10", "W", l) for l in (45, 58.4, 70)] + [("R10", "P", l) for l in (45, 51.7, 58.4, 70, 77.5, 85, 100)] + [("R18", "W", l) for l in (45, 58.4, 70)] + [("R18", "P", l) for l in (45, 51.7, 58.4, 70, 77.5, 85, 100)] + [("R34", "W", l) for l in (58.4, 85)]
KEY = {"W": lambda r: r[1], "P": lambda r: r[1] * r[2]}
if __name__ == "__main__":
    R = {d: pickle.load(open(f"out/rlscan_{d}.pkl", "rb")) for d in ("R10", "R18", "R34")}; U = {d: set() for d in R}
    for d, rule, lim in SLOTS:
        k = KEY[rule]; b = max((r for r in R[d] if r[4][0] <= lim), key=lambda r: (k(r), r[0])); q = [r for r in R[d] if k(r) > k(b) and lim < r[4][0] <= 1.012 * lim]; U[d] |= {r[0] for r in q}; print(d, rule, lim, b[0], round(b[4][0], 2), "above it within 1.2%:", len(q))
    print({d: len(v) for d, v in U.items()})
