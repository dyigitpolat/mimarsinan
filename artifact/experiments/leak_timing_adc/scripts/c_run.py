""
import collections
from lib import *
from mimarsinan.chip_simulation.array_run import ArrayExecutor, Converter, ConverterRanges, array_executor, flatten_program
from mimarsinan.chip_simulation.array_run.conversion import conversion_groups
from mimarsinan.chip_simulation.array_run.sharing import _kernel_groups
R20 = Path("/archive/runs/tcad_deployed_20261227/routeb_runs_r20"); EARLY = Path("records/revision/half_weights/runs"); MINE = D / "c_rows/runs"
PLANS = {"B0": R20 / "C1.T-INT.b.B0.256x256", "W1": EARLY / "C1.T-INT.b.W1.256x256", "W05": EARLY / "C1.T-INT.b.W05.256x256", "B5L": R20 / "C1.T-INT.b.B5L.256x64",
         "R128": MINE / "C1.T-INT.b.W05.128x256", "R512": MINE / "C1.T-INT.b.W05.512x256"}
DEV = Path("records/revision/noise/probe/flat/dev.pt"); TRAIN = Path("records/revision/throughput/n5/train512.pt")
CHUNK = int(os.environ.get("CHUNK", "50"))


class Checked:
    ""
    bad = 0
    def __getattr__(self, n): return getattr(torch, n)
    @staticmethod
    def bmm(a, b): o = torch.bmm(a, b); Checked.bad += int((o != torch.round(o)).sum()); return o


CENSUS = collections.Counter(); _adc = array_executor.adc
def adc(z, t, levels):
    out = _adc(z, t, levels); live = levels < 2 ** 40; CENSUS["conversions"] += int(live.expand_as(z).sum()); CENSUS["rounded"] += int(((out != z) & live).sum())
    CENSUS["beyond_range"] += int(((z.abs() > 2.0 ** t.double() * levels) & live).sum()); return out


def load(plan):
    src = run_folder(PLANS[plan]); m = harvest.load_mapping({"working_directory": str(src)}); p = flatten_program(m); return src, m, p, frozenset(p.reduction_layers())


def executor(m, p, **kw):
    kept = array_executor.flatten_program; array_executor.flatten_program = lambda _m, input_slot=None: p
    try: return ArrayExecutor(m, device="cpu", **kw)
    finally: array_executor.flatten_program = kept


def cores_of(plan):
    d = json.loads((run_folder(PLANS[plan]) / "Model Configuration.platform_constraints_resolved.json").read_text())["cores"]; return [{k: c.get(k) for k in ("count", "max_axons", "max_neurons")} for c in d]


def cal(plan, rows, out):
    t0 = time.time(); src, m, p, exact = load(plan); r = executor(m, p, rows_per_conversion=rows or None, exact_layers=exact).calibrate(torch.load(TRAIN, weights_only=False)["x"], chunk=CHUNK)
    keys = sorted(r.largest, key=str); np.savez(out / f"cal_{plan}_r{rows}.npz", **{str(i): r.largest[k] for i, k in enumerate(keys)})
    census = {}
    for bits in (8, 7, 6):
        conv, st_, top_ = Converter(bits, r), [], []
        for tile in p.tiles:
            if tile.layer in exact: continue
            g = conversion_groups(tile, rows or None); n = int(g.max()) + 1; st, L = conv.steps(tile, n); w = np.abs(p.blocks[tile.block].astype(np.float64)); st_.append(st.reshape(-1)); top_.append(np.stack([w[g == k].sum(0) for k in range(n)]).reshape(-1) * 15)
        st, top = np.concatenate(st_), np.concatenate(top_)
        census[bits] = dict(converted_columns=int(st.size), levels_per_sign=int(L), step_exponents={int(k): int((st == k).sum()) for k in np.unique(st)}, share_of_columns_with_step_above_1=float((st > 0).mean()), share_of_columns_whose_range_is_below_the_full_sum=float((np.ldexp(float(L), st) < top).mean()))
    write_json(out / f"cal_{plan}_r{rows}.json", dict(plan=plan, run=str(src), program_sha256=sha(src / "hybrid_mapping.pickle"), cores=cores_of(plan), rows_per_conversion=rows or "the rows of one core", passes=p.passes, writing_passes=p.writing_passes, tiles=len(p.tiles), exact_layers=sorted(map(str, exact)),
               layers=[str(k) for k in keys], groups={str(k): asha(v) for k, v in _kernel_groups(p, rows or None).items() if k not in exact}, ranges={str(k): asha(r.largest[k]) for k in keys if k not in exact}, adc=census, sums_off_integer=Checked.bad, train_images=512, train_sha256=sha(TRAIN), tree=tree_state(), s=round(time.time() - t0, 1), rss_gb=rss()))


def run(plan, bits, rows, lo, hi, out):
    t0 = time.time(); src, m, p, exact = load(plan); conv, kw = None, dict(rows_per_conversion=rows or None)
    if bits:
        c = json.loads((out / f"cal_{plan}_r{rows}.json").read_text()); assert c["program_sha256"] == sha(src / "hybrid_mapping.pickle"); z = np.load(out / f"cal_{plan}_r{rows}.npz")
        by = {str(t.layer): t.layer for t in p.tiles}; conv, kw = Converter(bits, ConverterRanges(rows or None, {by[k]: z[str(i)] for i, k in enumerate(c["layers"])})), {}
    d = torch.load(DEV); x, y = d["x"][lo:hi], d["y"][lo:hi].numpy(); array_executor.adc = adc; e = executor(m, p, converter=conv, exact_layers=exact, **kw); t = time.time(); o = e.run(x, chunk=CHUNK).numpy()
    n = f"{plan}_b{bits}_r{rows}_{lo:05d}_{hi:05d}"; np.save(out / f"{n}.npy", o); record = np.load(RA / "routeb/rows_r20/C1.T-INT.b.B0.256x256/packed_fp64.npy")[lo:hi]
    write_json(out / f"{n}.json", dict(plan=plan, adc_bits=bits, rows=rows, images=[lo, hi], correct=int((o.argmax(1) == y).sum()), differ_from_exact_record=int((o != record).sum()), census=dict(CENSUS), sums_off_integer=Checked.bad, outputs_sha256=asha(o), tree=tree_state(), run_s=round(time.time() - t, 1), s=round(time.time() - t0, 1), rss_gb=rss()))


def joined(out, plan, bits, rows):
    parts = sorted(out.glob(f"{plan}_b{bits}_r{rows}_*.npy")); at = 0
    for q in parts: lo, hi = map(int, q.stem.split("_")[-2:]); assert lo == at, (q, at); at = hi
    return (np.concatenate([np.load(q) for q in parts]), [json.loads(q.with_suffix(".json").read_text()) for q in parts]) if parts else (None, [])


def summary(out):
    y = torch.load(DEV)["y"].numpy(); ref_exact = np.load(RA / "routeb/rows_r20/C1.T-INT.b.B0.256x256/packed_fp64.npy"); rows_ = []; base = {}
    keys = sorted({tuple(q.stem.split("_")[:3]) for q in out.glob("*_b*_r*_*.npy")}, key=lambda k: (k[1], ["B0", "W1", "W05", "B5L", "R128", "R512"].index(k[0]), k[2]))
    for plan, b, r in keys:
        bits, rows = int(b[1:]), int(r[1:]); o, js = joined(out, plan, bits, rows); c = json.loads((out / f"cal_{plan}_r{rows}.json").read_text()) if (out / f"cal_{plan}_r{rows}.json").exists() else {}
        if bits not in base: base[bits] = (o, c, plan)
        f, fc, fp = base[bits]; n = min(len(o), len(f)); cs = collections.Counter()
        for j in js: cs.update(j["census"])
        rows_.append(dict(plan=plan, cores=c.get("cores"), adc_bits=bits or "exact", rows_per_conversion=rows or "core", passes=c.get("passes"), writing_passes=c.get("writing_passes"), images=len(o), reference=fp, equal_groups=c.get("groups") == fc.get("groups"), equal_ranges=c.get("ranges") == fc.get("ranges"),
                     layers_with_other_groups=sum(c["groups"][k] != fc["groups"].get(k) for k in c["groups"]) if c and fc else None, layers=len(c.get("groups", {})), outputs=int(o[:n].size), outputs_differ=int((o[:n] != f[:n]).sum()), images_with_a_difference=int((o[:n] != f[:n]).any(1).sum()), classes_differ=int((o[:n].argmax(1) != f[:n].argmax(1)).sum()), max_abs_delta=float(np.abs(o[:n] - f[:n]).max()),
                     correct=int((o.argmax(1) == y[:len(o)]).sum()), accuracy=round(100 * float((o.argmax(1) == y[:len(o)]).mean()), 2), correct_exact_adc=int((ref_exact[:len(o)].argmax(1) == y[:len(o)]).sum()), differ_from_exact_adc=int((o != ref_exact[:len(o)]).sum()), rounded_share=round(cs["rounded"] / max(cs["conversions"], 1), 4), beyond_range_share=cs["beyond_range"] / max(cs["conversions"], 1), sums_off_integer=sum(j["sums_off_integer"] for j in js), outputs_sha256=asha(o)))
    write_json(out / "C.json", rows_)
    for q in rows_: print({k: v for k, v in q.items() if k not in ("outputs_sha256",)})


array_executor.torch = Checked(); a = sys.argv; out = Path(a[-1]); out.mkdir(parents=True, exist_ok=True)
if a[1] == "cal": cal(a[2], int(a[3]), out)
elif a[1] == "run": run(a[2], int(a[3]), int(a[4]), int(a[5]), int(a[6]), out)
else: summary(out)
