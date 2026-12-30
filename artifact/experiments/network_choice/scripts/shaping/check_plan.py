""
import json, glob, re, widths, sys, time
from plan import *; NETS = {}
J = {j["id"]: j for f in glob.glob("records/refinement/barrier_elimination/out/b40/j_once_N242_*.json") for j in json.load(open(f))}; n = 0; et = eb = 0; t0 = time.time()
for f in glob.glob("records/refinement/barrier_elimination/out/b40/price/s_*_N242_*.json"):
    q = json.load(open(f)); j = J[q["id"]]; a = j["arch"]; d = a[:3]; ch = widths.channels(widths.width_of(a[4:])); cp = j["keys"]["layer_copies"]["copies"]; key, pp, pi, cls, nk = graph(d, pools(ch))

    from net import Net
    if a not in NETS: NETS[a] = Net(a)
    g = NETS[a].group(NETS[a].wl); lay = [l for l in g["layer"]]; c = tuple(1 if l is None else int(cp[str(l)]) for l in lay)
    assert len(c) == nk
    t, b = time_of(d, ch, c, j["D"], j["B"]); v = next(v for k, v in q["k"].items() if v.get("t_us")); et = max(et, abs(t / v["t_us"][1] - 1)); eb = max(eb, abs(b - q["peak_B"])); n += 1
    if abs(t / v["t_us"][1] - 1) > 1e-6 or abs(b - q["peak_B"]) > 1: print(q["id"], t, v["t_us"][1], b, q["peak_B"])
print(n, "plans, largest relative error in time", et, "in buffer (B)", eb, "wall", round(time.time() - t0, 1))
