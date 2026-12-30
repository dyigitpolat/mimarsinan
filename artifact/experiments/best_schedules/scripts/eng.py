""
import ctypes, pickle, json, os, sys, numpy as np
from pathlib import Path
from mimarsinan.mapping.support.resident_copies import _tiles
from mimarsinan.mapping.support.pipelined_multiplexing import layout_specs
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
PB_ = Path(os.environ.get("PBEST", "records/refinement/best_schedules")); L = ctypes.CDLL(str(PB_ / "scripts/libieng2.so")); IP = ctypes.POINTER(ctypes.c_int); ip = lambda a: a.ctypes.data_as(IP); I32 = np.int32
TC, TB, TS, W0 = 8 / 91, float(os.environ.get("BAR_NS", 465)) * 1e-3, 2 / 9 * 1e-3, 1 / 2912
EMAC, ELANE, ESYNC, EKEPT, EW, EBUF, EHOST = .15875e-6, 4.95e-6, .989e-3, .3474e-3, .3481e-3, 2.28e-6, .3067
LINK = 2.2791052
area = lambda N: .34 + .1154 * N + .0826 * -(-N // 4)
watts = lambda N, dram=True: (5 + .05 * N + .25 + (39 if dram else 0)) * 1e-3
BIG = [LayoutHardCoreType(256, 64, 1 << 20)]
class Net2:
    def __init__(s, arch, N=None, struct=None):
        if struct is None: m = json.loads((PB_ / f"out/struct/{arch}.json").read_text()); s.digest = m[str(N)]; struct = pickle.load(open(PB_ / f"out/struct/{arch}_{s.digest}.pkl", "rb"))
        s.arch = arch; d = struct; s.specs, s.prod = d["specs"], d["prod"]; s.keys = [("own", i) if k is None else k for i, k in enumerate(d["keys"])]; s.shared = [k is not None for k in d["keys"]]; s.macs, s.lane_ops = d["macs"] or 0, d["lane_ops"]
        tag = [(int(r), int(x.latency_tag or 0)) for r, x in zip(d["runs"], s.specs)]; tags = sorted(set(tag)); at = {t: i for i, t in enumerate(tags)}; s.lv = [at[t] for t in tag]; s.nl = len(tags); s.seg = [t[0] for t in tags]; s.by = [[] for _ in tags]
        for i, l in enumerate(s.lv): s.by[l].append(i)
        s.joins = [all(s.shared[i] for i in b) for b in s.by]; s.last = {}; s.prod = [[q for q in pr if s.seg[s.lv[q]] == s.seg[s.lv[i]]] for i, pr in enumerate(s.prod)]
        for i, pr in enumerate(s.prod):
            for q in pr: s.last[q] = max(s.last.get(q, -1), s.lv[i])
        s.nseg = len(set(s.seg)); s.rest = lambda N: s.lane_us(N) + LINK
        s.g, s.kc, s.rc = {}, {}, {}; s.level_tiles = [s.tiles(l, l + 1, None) for l in range(s.nl)]
    cells = lambda s, i: (int(s.specs[i].input_count) - int(s.specs[i].operand_axons)) * int(s.specs[i].output_count)
    def group(s, a, b):
        ""
        if (a, b) not in s.g:
            m = [i for l in range(a, b) for i in s.by[l]]; pos = {i: k for k, i in enumerate(m)}; order = list(dict.fromkeys(s.keys[i] for i in m)); kid = {k: j for j, k in enumerate(order)}; first = {}
            for i in m: first.setdefault(s.keys[i], i)
            tpl = [first[k] for k in order]; key = np.array([kid[s.keys[i]] for i in m], I32); n = np.bincount(key, minlength=len(order)); pp, pi = [0], []
            for i in m: pi += [pos[q] for q in s.prod[i] if q in pos]; pp.append(len(pi))
            out_ = sorted({q for i in m for q in s.prod[i] if q not in pos}); ox = {q: x for x, q in enumerate(out_)}; xp, xi = [0], []
            for i in m: xi += [ox[q] for q in s.prod[i] if q not in pos]; xp.append(len(xi))
            lay = {}
            for j, (k, t) in enumerate(zip(order, tpl)): p = s.specs[t].perceptron_index; lay.setdefault(("k", j) if p is None else ("p", int(p)), []).append(j)
            lk = np.zeros(len(order), I32)
            for x, js in enumerate(lay.values()): lk[js] = x
            wid = lambda q: int(s.specs[q].output_count); inside = {q for i in m for q in s.prod[i] if q in pos}
            s.g[a, b] = dict(m=m, key=key, tpl=tpl, n=n, lk=lk, names=[x[1] if x[0] == "p" else None for x in lay], ln=np.array([max(int(n[j]) for j in js) for js in lay.values()]), keys_of=list(lay.values()), kcells=np.array([s.cells(t) for t in tpl]),
                pp=np.array(pp, I32), pi=np.array(pi or [0], I32), xp=np.array(xp, I32), xi=np.array(xi or [0], I32), wx=np.array([wid(q) for q in out_] or [0], I32), nx=len(out_), w=np.array([wid(i) for i in m], I32), ext=np.array([int(s.last.get(i, -1) >= b) for i in m], I32),
                into=sum(map(wid, out_)) / 2, out=sum(wid(i) for i in m if s.last.get(i, -1) >= b) / 2, buf=sum(wid(q) for q in inside) / 2 * 2, bytes1=None)
            g = s.g[a, b]; g["bytes1"] = np.array([sum(int(g["kcells"][j]) for j in js) / 2 for js in g["keys_of"]])
            g["tk"] = [tuple(tpl[j] for j in js) for js in g["keys_of"]]; g["cap"] = tuple(int(x) if nm is not None and s.shared[tpl[js[0]]] else 1 for x, nm, js in zip(g["ln"], g["names"], g["keys_of"]))
        return s.g[a, b]
    def tiles(s, a, b, c):
        ""
        g = s.group(a, b); return sum(s.layer_tiles(a, b, x, r) for x, r in enumerate(c or (1,) * len(g["cap"])))
    def packed(s, a, b, c):
        ""
        g = s.group(a, b); return _tiles(layout_specs(s.specs, g["tpl"], [(c or (1,) * len(g["cap"]))[x] for x in g["lk"]]), BIG, True, True)
    def layer_tiles(s, a, b, x, r):
        g = s.group(a, b); h = s.kc.get((g["tk"][x], r))
        if h is None: t = g["tk"][x]; h = s.kc[t, r] = _tiles(layout_specs(s.specs, t, [r] * len(t)), BIG, True, True)
        return h
    def run(s, a, b, c, D, B):
        ""
        k = (a, b, c, D, B)
        if k not in s.rc:
            g = s.group(a, b); o = (ctypes.c_long * 3)(); cp = np.array([c[x] for x in g["lk"]], I32); L.iwave2(len(g["m"]), ip(g["key"]), ip(g["pp"]), ip(g["pi"]), len(cp), ip(cp), D, B, ip(g["w"]), ip(g["ext"]), g["nx"], ip(g["xp"]), ip(g["xi"]), ip(g["wx"]), o); s.rc[k] = (o[0], o[1], o[2] / 2)
        return s.rc[k]
    def loads(s, l, N, D, B):
        ""
        g = s.group(l, l + 1); runs = []; byn = {}
        for j, n in enumerate(g["n"]): byn.setdefault(int(n), []).append(j)
        for n, js in byn.items():
            cur = []
            for j in js:
                if cur and _tiles([s.specs[g["tpl"][x]] for x in cur + [j]], BIG, True, True) > N: runs.append((n, cur)); cur = []
                if not cur and _tiles([s.specs[g["tpl"][j]]], BIG, True, True) > N: return None
                cur.append(j)
            runs.append((n, cur))

        nth = np.zeros(len(g["m"]), int); seen = np.zeros(len(g["n"]), int); into = 0.0
        for i, j in enumerate(g["key"]): nth[i] = seen[j]; seen[j] += 1
        for n, js in runs:
            reads = {}
            for i in np.flatnonzero(np.isin(g["key"], js)): reads.setdefault(int(nth[i]), set()).update(g["xi"][g["xp"][i]:g["xp"][i + 1]].tolist())
            into += sum(float(g["wx"][list(v)].sum()) for v in reads.values() if v) / 2
        return sum(n for n, _ in runs) * B, sum(-(-n * B // D) for n, _ in runs), 0.0, len(runs), float(g["bytes1"].sum()), into
    def kept(s, a, b, D, into=None):
        ""
        g = s.group(a, b); return 2 * g["out"] if D == 1 else g["out"] + (g["into"] if into is None else into)
    def base_energy(s): return EMAC * s.macs + ELANE * s.lane_ops + EHOST
    def lane_us(s, N): return s.lane_ops / (4 * -(-N // 4)) / 842
def closed(net, N, K, B, passes, intervals, wbytes, kept, buf, dram=True):
    ""
    t = passes / B * TC + (intervals - 1) / B * TB + net.lane_us(N) + LINK + kept * TS + wbytes / K * W0; return t, net.base_energy() + (intervals - 1) / B * ESYNC + kept * EKEPT + buf * EBUF + wbytes / K * EW + watts(N, dram) * t
