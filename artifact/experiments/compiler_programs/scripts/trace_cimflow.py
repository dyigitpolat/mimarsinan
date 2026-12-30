""
import sys, json, glob, collections, multiprocessing as mp, math
RUN, OUT = sys.argv[1], sys.argv[2]; PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
isa = json.load(open(glob.glob(RUN + "/out/pipeline/*/isa_*.json")[0])); cg = json.load(open(glob.glob(RUN + "/out/pipeline/*/instructions_*.json")[0]))
import os; LM = int(os.environ.get("LOCAL_BYTES", 262144))
SPACES = [("macro", 524288), ("input_memory", LM), ("output_memory", LM), ("cim_input_reg", 1024), ("cim_output_reg", 8192), ("quant_memory", 512), ("spill_memory", 2048), ("global_memory", 33554432)]
BASE, o = {}, 0
for n, s in SPACES: BASE[n] = (o, o + s); o += s
def space(a):
    for n, (lo, hi) in BASE.items():
        if lo <= a < hi: return n
    raise ValueError(a)
VEC = {0: "vector add", 1: "add scalar", 2: "vector multiply", 3: "quantize", 4: "residual add and quantize", 5: "residual multiply and quantize", 6: "vector maximum", 7: "multiply by scalar", 8: "floor", 9: "set", 10: "softmax", 11: "reduce maximum", 12: "exp", 13: "reduce sum", 14: "divide", 15: "subtract", 16: "sqrt", 17: "gelu"}
P = lambda s: math.prod(s)

def align(code, tasks):
    ""
    cuts, pc = [], 3
    LI, SLI = 0b101100, 0b101101
    def fixed(t, pc):
        op, a = t["op"], t["attr"]; s = P(a["shape"]) if "shape" in a else None
        def li(k, reg, val=None): return pc + k < len(code) and code[pc + k]["opcode"] == LI and code[pc + k]["rd"] == reg and (val is None or code[pc + k]["imm"] == val)
        def oc(k, v): return pc + k < len(code) and code[pc + k]["opcode"] == v
        if op == "read": return 4 if li(0, 0, BASE["global_memory"][0]) and li(1, 1, BASE["macro" if a["tensor_type"] == "weight" else "input_memory"][0]) and li(2, 2, s) and oc(3, 0b110000) else 0
        if op == "write": n = 6 if a.get("write_id") is not None else 4; return n if li(0, 0, BASE["output_memory"][0]) and li(1, 1, BASE["global_memory"][0]) and li(2, 2, s) and oc(n - 1, 0b110000) else 0
        if op == "send": return 5 if li(0, 0, BASE["output_memory"][0]) and li(2, 2, s) and oc(4, 0b110100) else 0
        if op == "receive": return 5 if li(0, 0, BASE["input_memory"][0]) and li(2, 2, s) and oc(4, 0b110110) else 0
        if op == "wait_write": return 4 if li(0, 0, -1) and oc(3, 0b111101) else 0
        if op == "add": return 8 if all(oc(k, SLI) for k in range(3)) and oc(7, 0b010100) and code[pc + 7]["funct"] == 0 and li(3, 1, BASE["input_memory"][0]) else 0
        return None
    def tail_ok(k, pc):
        while k < len(tasks):
            n = fixed(tasks[k], pc)
            if n is None: return True
            if n == 0: return False
            pc += n; k += 1
        return pc == len(code) - 3
    sizes = {}
    for k, t in enumerate(tasks):
        n = fixed(t, pc)
        if n is None:
            key = json.dumps([t["op"], t["attr"]["X_shape"], t["attr"]["W_shape"], t["attr"]["padding"], t["attr"]["strides"]])
            if key in sizes and tail_ok(k + 1, pc + sizes[key]): n = sizes[key]
            else:
                n = 1; nxt = tasks[k + 1] if k + 1 < len(tasks) else None
                while not tail_ok(k + 1, pc + n) or (nxt is not None and nxt["op"] in ("conv", "depthwise_conv")): n += 1; assert pc + n < len(code), (k, t)
                sizes[key] = n
        assert n, (k, t, code[pc:pc + 6]); cuts.append((pc, pc + n)); pc += n
    assert pc == len(code) - 3, (pc, len(code)); return cuts

def one(core):
    code = isa[str(core)]; name = f"core_{core // 8}_{core % 8}" if len(isa) > 60 else None
    side = math.isqrt(sum(k != "metadata" for k in isa)); name = f"core_{core // side}_{core % side}"
    tasks, owner = [], []
    for s, st in cg[name]["stages"].items():
        for t in st["instructions"]: tasks.append(t); owner.append((int(s), st["cluster_id"], st["weight_replica_id"]))
    cuts = align(code, tasks); start = {a: k for k, (a, b) in enumerate(cuts)}
    G, S = [0] * 64, [0] * 32; pc = 0; cur = -1; segs = []; writer = {}; kinds = collections.Counter(); scal = set(); steps = 0
    lastw = {}
    seg = None
    import bisect
    owner_map = {n: [] for n in BASE}
    def put(lo, hi, k):
        L = owner_map[space(lo)]; i = bisect.bisect_left(L, (lo, -1, -1))
        if i > 0 and L[i - 1][1] > lo: i -= 1
        new = []; j = i
        while j < len(L) and L[j][0] < hi:
            a, b, q = L[j]
            if b <= lo: new.append(L[j]); j += 1; continue
            if a < lo: new.append((a, lo, q))
            if b > hi: tail = (hi, b, q)
            else: tail = None
            j += 1
            if tail: new.append((lo, hi, k)); new.append(tail); L[i:j] = new; return
        new.append((lo, hi, k)); L[i:j] = new
    def get(lo, hi):
        L = owner_map[space(lo)]; i = bisect.bisect_left(L, (lo, -1, -1)); r = []
        if i > 0 and L[i - 1][1] > lo: i -= 1
        p = lo
        while i < len(L) and L[i][0] < hi:
            a, b, q = L[i]
            if b > lo:
                if a > p: r.append((p, a, -1))
                r.append((max(a, lo), min(b, hi), q)); p = b
            i += 1
        if p < hi: r.append((p, hi, -1))
        return r
    def rd(a, n, unit):
        if n <= 0: return
        k = ("r", unit, a, n)
        if k in seen: return
        seen.add(k); m = seg["reads"].setdefault(unit + " <- " + space(a), []); m.append((a, a + n))
        for lo, hi, q in get(a, a + n):
            if q != cur: seg["from"][(space(lo), q)] = seg["from"].get((space(lo), q), 0) + hi - lo
    def wr(a, n, unit):
        if n <= 0: return
        k = ("w", unit, a, n)
        if k in seen: return
        seen.add(k); seg["writes"].setdefault(unit + " -> " + space(a), []).append((a, a + n)); put(a, a + n, cur)
    while pc < len(code):
        if pc in start and (cur != start[pc]):
            cur = start[pc]; seen = set(); seg = {"task": cur, "ops": collections.Counter(), "reads": {}, "writes": {}, "from": {}}; segs.append(seg)
        elif seg is None: seen = set(); seg = {"task": -1, "ops": collections.Counter(), "reads": {}, "writes": {}, "from": {}}
        i = code[pc]; o = i["opcode"]; steps += 1; nxt = pc + 1
        if o == 0b101100: G[i["rd"]] = i["imm"]
        elif o == 0b100100:
            v, m, f = G[i["rs"]], i["imm"], i["funct"]; G[i["rd"]] = v + m if f == 0 else v - m if f == 1 else v * m if f == 2 else int(v / m) if f == 3 else v % m if f == 7 else min(v, m) if f == 8 else None
        elif o == 0b100000:
            a, b, f = G[i["rs"]], G[i["rt"]], i["funct"]; G[i["rd"]] = {0: lambda: a + b, 1: lambda: a - b, 2: lambda: a * b, 3: lambda: a // b, 7: lambda: a % b, 8: lambda: min(a, b), 9: lambda: max(a, b), 15: lambda: int(a < b), 14: lambda: int(a > b)}[f]()
        elif o == 0b101101: S[i["rd"]] = i["imm"]
        elif o == 0b101110: S[i["rd"]] = G[i["rs"]]
        elif o == 0b101111: G[i["rd"]] = S[i["rs"]]
        elif o in (0b101000, 0b101001):
            a = G[i["rs"]] + i["imm"]; scal.add(space(a)); assert space(a) == "spill_memory", a
            if o == 0b101001: writer[a] = G[i["rt"]]
            else: G[i["rd"]] = writer.get(a, 0)
        elif 0b111000 <= o <= 0b111011:
            a, b = G[i["rs"]], G[i["rt"]]
            if (a == b, a != b, a > b, a < b)[o - 0b111000]: nxt = pc + i["imm"]
        elif o == 0b111100: nxt = pc + i["imm"]
        elif o & 0b111100 == 0b110000:
            a, b, n = G[i["rs"]] + (i["imm"] if o & 2 else 0), G[i["rd"]] + (i["imm"] if o & 1 else 0), G[i["rt"]]
            u = "copy"; seg["ops"][f"copy {space(a)} to {space(b)}"] += 1; seg["ops"][f"bytes {space(a)} to {space(b)}"] += n; rd(a, n, u); wr(b, n, u)
        elif o == 0b110100: a, n = G[i["rs"]], G[i["re"]]; seg["ops"]["send"] += 1; seg["send"] = (G[i["rt"]], G[i["rf"]], n); rd(a, n, "send")
        elif o == 0b110110: a, n = G[i["rd"]], G[i["re"]]; seg["ops"]["receive"] += 1; seg["receive"] = (G[i["rs"]], G[i["rf"]], n); wr(a, n, "receive")
        elif o in (0b111111, 0b111101): seg["ops"]["synchronize"] += 1
        elif o == 0b000000:
            assert i.get("GRP", 0) == 1 and not i.get("SP_V") and not i.get("SP_B") and not i.get("BATCH")
            n, step, act, row = G[i["rt"]], S[6], S[4], G[i["re"]]; seg["ops"]["matrix-vector product"] += 1; seg["ops"]["products"] += n * act * S[5]
            for g in range(act): rd(G[i["rs"]] + g * step, n * S[0] // 8, "product")
            rd(BASE["macro"][0] + row * 32 * 16 * 64 * 1, 32 * 16 * 64, "product")
        elif o == 0b001000: assert not i["OSUM"] and not i["OSUM_MOV"]; seg["ops"]["read out products"] += 1; wr(G[i["rd"]], 8192, "product")
        elif o & 0b110011 == 0b010000:
            f, n, k = i["funct"], G[i["re"]], ((o >> 2) & 3) + 1; seg["ops"][VEC[f]] += 1; seg["ops"][VEC[f] + ", elements"] += n
            kinds[(VEC[f], S[16], S[17], S[20])] += 1; u = VEC[f]
            if f == 3: rd(G[i["rs"]], n * 4, u); rd(G[i["rt"]], 8, u + " (bias, scale)"); rd(S[21], 4, u + " (zero point)"); wr(G[i["rd"]], n, u)
            elif f in (0, 2): rd(G[i["rs"]], n * S[16] // 8, u); rd(G[i["rt"]], n * S[17] // 8, u); wr(G[i["rd"]], n * S[20] // 8, u)
            elif f == 9: wr(G[i["rd"]], n * S[20] // 8, u)
            else: raise ValueError(f)
        else: raise ValueError(o)
        pc = nxt
    def merge(L):
        r = []
        for a, b in sorted(L):
            if r and a <= r[-1][1]: r[-1][1] = max(r[-1][1], b)
            else: r.append([a, b])
        return r
    out = []
    for g in segs:
        k = g["task"]; t = tasks[k]; rel = lambda d: {n: [[a - BASE[n.split()[-1]][0], b - BASE[n.split()[-1]][0]] for a, b in merge(v)] for n, v in d.items()}
        out.append({"core": core, "task": k, "stage": owner[k][0], "layer": owner[k][1], "copy": owner[k][2], "op": t["op"], "attr": t["attr"], "code": cuts[k][1] - cuts[k][0], "ops": dict(g["ops"]), "reads": rel(g["reads"]), "writes": rel(g["writes"]),
                    "from": [[s, q, n] for (s, q), n in g["from"].items()], **{x: g[x] for x in ("send", "receive") if x in g}})
    return {"core": core, "steps": steps, "static": len(code), "vector_kinds": [[*k, v] for k, v in kinds.items()], "scalar_memory": sorted(scal), "segments": out}

if __name__ == "__main__":
    cores = sorted(int(k) for k in isa if k != "metadata")
    with mp.Pool(PROCS) as p: r = p.map(one, cores, chunksize=1)
    json.dump({"run": RUN, "metadata": isa.get("metadata"), "cores": r}, open(OUT, "w")); print(OUT, "cores", len(r), "static", sum(c["static"] for c in r), "executed", sum(c["steps"] for c in r))
