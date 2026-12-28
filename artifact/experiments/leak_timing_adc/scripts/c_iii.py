""
from lib import *
import glob
J = lambda s: np.concatenate([np.load(f) for f in sorted(glob.glob(str(D / f"out/C/{s}_*.npy")))]); a, b = J("W05_b6_r128"), J("R128_b6_r0"); g = [json.loads((D / f"out/C/cal_{n}.json").read_text()) for n in ("W05_r128", "R128_r0")]
r = dict(outputs=int(a.size), outputs_differ=int((a != b).sum()), equal_groups=g[0]["groups"] == g[1]["groups"], equal_ranges=g[0]["ranges"] == g[1]["ranges"], passes=[q["passes"] for q in g]); write_json(D / "out/C/C_iii.json", r); print(r)
