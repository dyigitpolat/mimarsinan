""
import sys, os
sys.path.insert(0, "records/revision/throughput/f4")
import lib as F4
from lib import Bench, CHIPS
sys.path.pop(0)
import srch, pick2
from pick2 import *
srch.LIM = pick2.LIM = 1 << 20; pick2.is_cut = lambda n: False
def bench_net(cores, _c={}):
    f = PB_ / "out/struct/imagenet_r18.pkl"
    if not f.exists():
        from mimarsinan.mapping.support.pipelined_multiplexing import census_producers
        from mimarsinan.mapping.support.position_multiplexing import copy_keys
        b = Bench("r18", 576); c = b.census; specs = list(c.softcores); w = F4.wires_of(c); d = dict(specs=specs, prod=census_producers(w, len(specs)), keys=copy_keys(specs, None), runs=list(w.spec_runs) if w.spec_runs is not None else None, macs=0, lane_ops=0); t = f.with_suffix(f".{os.getpid()}"); pickle.dump(d, open(t, "wb")); os.replace(t, f)
    if "n" not in _c: _c["n"] = Net2("imagenet_r18", struct=pickle.load(open(f, "rb"))); _c["n"].digest = "x"
    return _c["n"]
def rate(n, K, B, D, P, I, w, kept, load=None):
    ""
    return P / B * TC + (I - len(set(n.seg))) / B * TB + kept * TS + w / (load or K) * W0
