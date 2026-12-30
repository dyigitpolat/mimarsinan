""
import select2, glob
from select2 import *
b = sys.argv[1]
for f in sorted(glob.glob(str(PB_ / f"out/bar/R*_{b}.pkl"))):
    a = Path(f).stem.rsplit("_", 1)[0]; n = net(a, 242); pool = merged(f)[n.digest]; r = {}
    for rule in (True, False): P = ours(n, pool, 242, 64, stay=False, rule=rule); r[rule] = (min(p.t for p in P), min(p.e for p in P), min((p.t for p in P if p.once), default=None))
    print(f"{a:24s} time {r[True][0]:.2f} -> {r[False][0]:.2f} ({100 * (1 - r[False][0] / r[True][0]):.2f}%) energy {r[True][1]:.2f} -> {r[False][1]:.2f} ({100 * (1 - r[False][1] / r[True][1]):.2f}%) one load {r[True][2]} -> {r[False][2]}", flush=True)
