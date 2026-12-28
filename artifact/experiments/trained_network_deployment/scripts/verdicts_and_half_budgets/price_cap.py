""
from klib import *
RB = RA / "12_tcad_readiness/e2e/routeb/rows_r20"; P = Pricer("R18-w100"); out = []
ROWS = {"shared": (RB / "C1.T-INT.b.B5L.256x64/config.json", {}), "turn": (RB / "C1.T-INT.b.B5m.256x64/config.json", {"max_schedule_passes": 8192}), "unrolled": (RB / "C1.T-INT.b.B5.256x64/config.json", {})}

def one(name, n):
    row, keys = ROWS[name]; q = P.price(keys, [("g22", "host"), ("g22", "nohost")], cores=n, row=row); q.update(plan=name); out.append(q); v = q["k"].get("g22|host|64") or {}
    print(name, n, q.get("refusal") or q.get("error"), v.get("passes"), v.get("written"), v.get("t_us") and round(v["t_us"][1] / 1e3, 3), v.get("area_mm2") and v["area_mm2"][1], q["wall"], flush=True); return v
for name in ROWS: one(name, 242)
least = {}
for name, lo, hi in (("shared", 684, 800), ("turn", 684, 800)):
    while hi - lo > 1:
        m = (lo + hi) // 2; v = one(name, m)
        if v.get("written") == 0: hi = m
        else: lo = m
    if not any(q["plan"] == name and q["cores"] == hi and q["k"] for q in out): one(name, hi)
    least[name] = hi
C = 256 * 64; W = 11215332
json.dump(dict(commit=commit(), weights_with_output_biases=W, distinct_weight_cells_without_biases=11210432, cells_per_core=C, least_cores_one_copy=least, rows=out), open(sys.argv[1], "w"), indent=1, default=str); print(least)
