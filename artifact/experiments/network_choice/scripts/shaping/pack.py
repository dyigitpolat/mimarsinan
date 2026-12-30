""
import pickle, dataclasses, shape as S
from pathlib import Path
from mimarsinan.mapping.support.resident_copies import _tiles
from mimarsinan.mapping.support.pipelined_multiplexing import layout_specs
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
R = Path("records/revision"); _T, _K = {}, {}; CT = [LayoutHardCoreType(256, 64, 242)]
def template(d):
    if d not in _T:
        z = pickle.load(open(R / f"filling_networks/price/out/struct_{d}-{dict(R10='k097', R18='k065', R34='k044')[d]}.pkl", "rb")); f = {}
        for s, k in zip(z["specs"], z["keys"]): f.setdefault(("own", id(s)) if k is None else k, s)
        _T[d] = sorted(f.values(), key=lambda s: int(s.latency_tag or 0))
    return _T[d]
def specs(d, ch):
    T = template(d); L = S.layers(d, ch); body = [s for s in T if s.perceptron_index is not None][:-2]; pool = [s for s in T if s.perceptron_index is None][0]; head = [s for s in T if s.perceptron_index is not None][-2:]
    m = len(L) - len(body) - 2; T = body + [pool] * m + head; assert len(T) == len(L)
    return [dataclasses.replace(s, input_count=l[1], operand_axons=l[2], output_count=l[3], **({"area": (l[1]) * l[3]} if "area" in {f.name for f in dataclasses.fields(s) if f.init} else {})) for s, l in zip(T, L)]
def cores(d, ch, c, n=242):
    ""
    k = (d, ch, c, n)
    if k not in _K:
        assert n == 242
        t = specs(d, ch); _K[k] = _tiles(layout_specs(t, list(range(len(t))), c), CT, True, True)
    return _K[k]
def fits(d, ch, c, n=242):
    s = S.cores(d, ch, c)
    if s <= n: return True
    if s > n + 14: return False
    x = cores(d, ch, c, n); return x is not None and x <= n
