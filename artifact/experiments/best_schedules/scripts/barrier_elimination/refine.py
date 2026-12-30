""
import sys, multiprocessing as mp
from net import *
LIM = int(__import__("os").environ.get("BUF_KB", 40)) * 1024; NET = {}
def task(arg):
    a, NC, once, ls, g = arg
    if (a, NC) not in NET: NET.clear(); NET[a, NC] = Net(a, cores=NC)
    n = NET[a, NC]; cells = n.group(ls)["cells"]; out = dict(g)
    for B in sorted({b for b, _d in g}):
        ds = sorted(d for b, d in g if b == B)
        for D in range(2, 49):
            if D in ds or D > max(ds) + 8: continue
            near = [d for d in ds if d < D][-1:] + [d for d in ds if d > D][:1]; keep = []
            for c in {r[4] for d in near for r in g[B, d]}:
                p, e, pk = n.run(ls, c, D, B, once)
                if pk <= LIM: keep.append((p, e, float((cells * np.array(c)).sum()) / 2, pk, c))
            keep.sort(); par = []
            for r in keep:
                if not any(q[0] <= r[0] and q[1] <= r[1] and q[2] <= r[2] for q in par): par.append(r)
            if par: out[B, D] = par
    n.rc.clear(); return ls, out
if __name__ == "__main__":
    OD = Path(sys.argv[2]); OD.mkdir(parents=True, exist_ok=True)
    with mp.Pool(int(sys.argv[1])) as p:
        for f in map(Path, sys.argv[3].split(",")):
            if (OD / f.name).exists(): continue
            d = pickle.load(open(f, "rb")); d["groups"] = dict(p.imap_unordered(task, [(d["arch"], d["N"], d["side"] == "once", ls, g) for ls, g in d["groups"].items()])); pickle.dump(d, open(OD / f.name, "wb")); print(f.name, flush=True)
