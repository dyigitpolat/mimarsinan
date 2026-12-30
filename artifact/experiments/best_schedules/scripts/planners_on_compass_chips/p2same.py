""
import p2o
from p2o import *
import s2same; s2same.LIM = 1 << 20; out = {}
for c, N in (("M", 256), ("L", 576)):
    for K in (1, 16, 64): (t, _low, G), decl = s2same.search(n, N, K); out[f"{c}|{K}"] = dict(per_s=1e6 / t, declared_per_s=1e6 / decl, groups=G); print(c, K, "same rule", round(1e6 / t, 1), "declared", round(1e6 / decl, 1), flush=True)
(PB_ / "out/buf/p2same.json").write_text(json.dumps(out, default=float))
