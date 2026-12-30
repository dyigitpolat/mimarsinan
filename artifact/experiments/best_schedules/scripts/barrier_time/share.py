""
import sys, json, numpy as np
sys.path.insert(0, "records/revision/filling_networks/price/scripts")
from fastplan import *
BR = Path("records/refinement/barrier_time"); J = {j["id"]: j for j in json.loads((BR / "out/jobs.json").read_text())}; NETS = {}
DS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64)
def wave(g, copies, B):
    n = len(g["m"]); c = np.asarray(copies, np.int32); t = np.zeros(n * B, np.int32); la = np.zeros(n * B, np.int32)
    P = L.wave(n, p(g["key"]), p(g["pp"]), p(g["pi"]), g["nk"], p(c), B, p(t), p(la)); return P, t, la
def pk(g, B, P, t, la, stay=0): t2 = la + stay * (la > t); return L.peak(len(g["m"]), B, P + 1, p(t), p(t2.astype(np.int32)), p(g["w"])) / 2
def groups(n, k):
    ends = k.get("wavefront_group_ends")
    if ends is None: return n.partition(k.get("wavefront_group_cores"))
    out = []; cur = []
    for l in n.levels:
        if any(n.keys[i] is None for i in n.by[l]):
            if cur: out.append((True, tuple(cur))); cur = []
            out.append((False, (l,))); continue
        cur.append(l)
        if l in ends: out.append((True, tuple(cur))); cur = []
    if cur: out.append((True, tuple(cur)))
    return tuple(out)
def analyse(i, ds=DS):
    j = J[i]; k = j["keys"]; B = j["B"]; key = (j["arch"], j["N"]); n = NETS.setdefault(key, Net(j["arch"], cores=j["N"])); part = groups(n, k); cop = {int(a): int(b) for a, b in ((k.get("layer_copies") or {}).get("copies") or {}).items()}
    fixed = [0, 0]; base = 0; steps = {d: [0, 0, 0.0, 0.0] for d in ds}
    for w, ls in part:
        if not w: base += B; fixed[0] += B; [steps[d].__setitem__(slice(0, 2), [steps[d][0] + 1, steps[d][1] + B]) for d in ds]; continue
        g = n.group(ls); c = np.array([min(cop.get(int(l), 1) if l is not None else 1, int(m)) for l, m in zip(g["layer"], g["n"])], np.int32) if cop else np.array(n.fill(ls), np.int32)
        P, t, la = wave(g, c, B); base += P; nn = len(g["m"]); dst = np.repeat(np.arange(nn), np.diff(g["pp"])); lo = np.concatenate([t[b * nn:(b + 1) * nn][g["pi"]] for b in range(B)]); hi = np.concatenate([t[b * nn:(b + 1) * nn][dst] for b in range(B)])
        need = np.full(P + 1, -1, np.int64); np.maximum.at(need, hi, lo); last = -1; cnt = 0
        for q in range(P):
            if need[q] >= 0 and last < need[q]: last = q - 1; cnt += 1
        fixed[0] += cnt + 1
        for d in ds:
            E, te, le = wave(g, c * d, B); keyB = np.tile(g["key"], B); use = np.zeros((E, g["nk"]), np.int32); np.add.at(use, (te, keyB), 1); s = int(np.ceil(use / c).max(1).sum())
            steps[d][0] += E; steps[d][1] += s; steps[d][2] = max(steps[d][2], pk(g, B, E, te, le)); steps[d][3] = max(steps[d][3], pk(g, B, E, te, le, 1))
    return dict(id=i, arch=j["arch"], N=j["N"], B=B, groups=len(part), passes=base / B, needed_barriers_same_order=fixed[0] / B, step={d: dict(barriers=v[0] / B, passes=v[1] / B, waiting_B=v[2], waiting_with_read_interval_B=v[3]) for d, v in steps.items()})
if __name__ == "__main__":
    out = {}
    for i in ("s_R10-s128_224_256_256_N242_B16", "s_R10-s128_224_256_256_N242_B1", "k137", "k113", "s_R18-w050_N242_B16", "s_R18-w050_N242_B1", "s_R18-w100_N740_B16"):
        out[i] = r = analyse(i); print(i, "passes", r["passes"], "needed in the same order", r["needed_barriers_same_order"], flush=True)
        for d, v in r["step"].items(): print("   D", d, {a: round(b, 1) for a, b in v.items()}, flush=True)
    if len(sys.argv) > 2:
        for i, j in J.items():
            if i not in out and j["N"] == 242:
                try: out[i] = analyse(i, DS if j["B"] == 1 or j["arch"].startswith("R10") else (1, 2, 4, 8, 16))
                except Exception as x: print("failed", i, x)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=0))
