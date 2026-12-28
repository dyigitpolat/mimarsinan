""
import concurrent.futures as cf, gc, json, sys, threading, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import *

LANES, BUILD = {"M": 3}, threading.Lock()
SAMPLE = {"M": 100, "S": 50, "C": 50, "Z": 50}
if len(sys.argv) > 1:
    doc, group, OUT, DEVICE = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], Path(sys.argv[3]).resolve(), sys.argv[4]


class Group:
    def __init__(self, g, record):
        self.plan, self.record = g["plan"], record; t = time.time(); self.net = Net(g["net"], g.get("file")); self.mapping = load_plan(self.plan); t1 = time.time()
        if self.net.data is None: self.program = flatten_program(self.mapping)
        else:
            import tuned_program as TP
            self.program = TP.tuned_program(self.mapping, self.net.data)
        self.pool = pool_layers(self.program); self.ranges = None; self.facts, self.codes = facts(self.program), driven_codes(self.program); self.times = dict(load_s=round(t1 - t, 1), flatten_s=round(time.time() - t1, 1))
        w = run_folder(self.plan); f = w / f"{json.loads((w / 'metadata.json').read_text())['hybrid_mapping'][1]}.pickle"
        self.source = dict(plan=self.plan, folder=str(w), copies=PLANS[self.plan][1], size=PLANS[self.plan][2], program_file=f.name, program_sha256=sha(f))

    def executor(self, device, **kw):
        with BUILD:
            kept = array_executor.flatten_program; array_executor.flatten_program = lambda m, input_slot=None: self.program
            try: e = ArrayExecutor(self.mapping, device=device, input_drive=DRIVE, **kw); assert e.input_drive == DRIVE; return e
            finally: array_executor.flatten_program = kept

    def converter(self, bits, device):
        ""
        if not bits: return None
        if self.ranges is None: self.ranges = self.executor(device).calibrate(torch.load(HERE / "train512.pt", weights_only=False)["x"])
        return Converter(int(bits), self.ranges)


def age(curve): return "as published, no age stated" if curve.age_s is None else f"{curve.age_s:g} s after the write"


def driven_codes(program):
    ""
    zero, held = program.columns.zero_codes(), program.columns._held; found = {}
    for r in program.reads:
        c = r.inputs[zero[r.inputs] != 0]
        if len(c): found.setdefault(str(program.tiles[r.tile].layer), set()).update(zip(held[2][c] - zero[c], held[3][c] - zero[c]))
    return {k: [float(min(a for a, _ in v)), float(max(b for _, b in v))] for k, v in found.items()}


def spread(acc, seed=0):
    ""
    a = np.asarray(acc); r = np.random.default_rng(seed); b = np.array([a[r.integers(0, len(a), len(a))].std(ddof=1) for _ in range(10000)])
    return dict(mean=float(a.mean()), se=float(a.std(ddof=1) / len(a) ** 0.5), sd=float(a.std(ddof=1)), sd_interval95=np.percentile(b, [2.5, 97.5]).round(3).tolist(), least=float(a.min()), percentiles_5_50_95=np.percentile(a, [5, 50, 95]).round(2).tolist())


def lane(g, kw, exact, law, kind, mine, first, x, y, K, loads):
    ""
    before, d0 = CheckedTorch.count(), draws(); cells0 = d0.cells; e = g.executor(DEVICE, **kw); out = {}
    if law is not None and kind in "MS": d0.plan(g.program, exact, [(d, b) for d in mine for b in range(loads)], ahead=6 if kind == "M" else 1)
    else: d0.plan(g.program, exact, [], 0)
    for d in mine:
        o = e.run(x, deployment=d, batch=K).cpu()
        out[d] = ((o.argmax(1) == y).numpy(), o[:SAMPLE[kind]].clone() if d == first else None, o.numpy() if kind in "CZ" else None)
    after = CheckedTorch.count(); return out, {k: after[k] - before.get(k, 0) for k in after}, d0.cells - cells0


def again(g, kw, exact, x, first, K, n, held):
    ""
    t = time.time(); before = CheckedTorch.count(); draws().plan(g.program, exact, [], 0); o = g.executor("cpu", **kw).run(x[:n], deployment=first, batch=K); after = CheckedTorch.count(); gc.collect()
    return dict(images=n, deployment=first, loads=1 if K is None else n // K, outputs=int(o.numel()), differing=int((o != held).sum()), device_of_the_run=DEVICE, wall_s=round(time.time() - t, 1)), {k: after[k] - before.get(k, 0) for k in after}


def job(g, j, beside):
    ""
    kind, first, count = j["kind"], j.get("first", 1), j.get("count", 1); t0 = time.time()
    law = None if j.get("curve") is None else declared_cell_error(dict(cell_error=CURVES[j["curve"]])); exact = g.pool | frozenset(tuple(v) for v in j.get("exact_layers", ()))
    kw = dict(error=law, converter=g.converter(j.get("bits"), DEVICE), draws="kernel" if kind == "C" else "write", exact_layers=exact)
    x, y = development(permuted=kind in "MS"); x, y = x[:j.get("images", IMAGES)], y[:j.get("images", IMAGES)]; K = 50 if kind == "M" else None; loads = 1 if K is None else len(x) // K
    if DEVICE != "cpu": torch.cuda.reset_peak_memory_stats()
    all_, n = list(range(first, first + count)), min(LANES.get(kind, 1), count); t1 = time.time()
    if n == 1: parts = [lane(g, kw, exact, law, kind, all_, first, x, y, K, loads)]
    else:
        with cf.ThreadPoolExecutor(n) as pool: parts = [f.result() for f in [pool.submit(lane, g, kw, exact, law, kind, all_[i::n], first, x, y, K, loads) for i in range(n)]]
    found = {d: v for p, *_ in parts for d, v in p.items()}; ok, kept, held = [found[d][0] for d in all_], [found[d][2] for d in all_ if found[d][2] is not None], found[first][1]
    run_s, cells, off = time.time() - t1, sum(p[2] for p in parts), {k: sum(p[1].get(k, 0) for p in parts) for k in set().union(*(p[1] for p in parts))}
    gc.collect()
    peak = None if DEVICE == "cpu" else (round(torch.cuda.max_memory_allocated() / 2**30, 2), round(torch.cuda.max_memory_reserved() / 2**30, 2)); m = min(SAMPLE[kind], len(x))
    waits = beside.submit(again, g, kw, exact, x, first, K, m, held[:m]); run_wall = time.time() - t0
    return lambda: row(g, j, kind, first, count, loads, K, law, exact, x, y, ok, kept, run_s, run_wall, cells, off, peak, n, *waits.result())


def row(g, j, kind, first, count, loads, K, law, exact, x, y, ok, kept, run_s, run_wall, cells, off, peak, lanes, repeat, off_cpu):
    ok = np.array(ok); acc = ok.mean(1) * 100; off = {k: off.get(k, 0) + off_cpu.get(k, 0) for k in {**off, **off_cpu}}; r = dict(job=j["id"], record=g.record, spec=j, net=g.net.record, program=g.source, **g.facts, exact_layers=sorted(map(str, exact)), images=len(x), deployments=count, first_deployment=first, loads=count * loads,
             correct=ok.sum(1).tolist() if count <= 12 else None, inputs=dict(drive=DRIVE, signed_codes=g.codes), converters="exact" if not j.get("bits") else f"{j['bits']} bits per core", cell_ages=None if law is None else dict(rewritten_tiles=age(law.rewritten_curve), stationary_tiles=age(law.curve)), repeat_on_cpu=repeat, off_grid_sums=off, drawn_cells=cells)
    if kind == "M":
        per = ok[:, :loads * K].reshape(-1, K).mean(1) * 100; r.update(images_per_load=K, mean=float(per.mean()), se=float(per.std(ddof=1) / len(per) ** 0.5), load_sd=float(per.std(ddof=1)))
    elif kind == "S": r.update(images_per_load=len(x), **(spread(acc) if count > 1 else dict(mean=float(acc.mean()))), accuracy=acc.round(3).tolist())
    else:
        o = np.stack(kept); f = OUT / "outputs" / f"{j['id'].replace(':', '__')}.npy"; f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp.npy"); np.save(tmp, o); tmp.replace(f)
        r.update(outputs_file=str(f), outputs_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in o], accuracy=acc.round(3).tolist(), mean=float(acc.mean()))
        if kind == "Z" and g.net.data is None:
            ref = np.load(RA / Path(PLANS[g.plan][0]).name / "packed_fp64.npy") if (RA / Path(PLANS[g.plan][0]).name / "packed_fp64.npy").exists() else np.load(RA / "C1.T-INT.b.B0.256x256" / "packed_fp64.npy")
            r["differing_from_the_frozen_record"] = int((o[0] != ref[:len(x)]).sum())
        if kind == "Z" and g.net.data is not None:
            r["training_code"] = dict(correct_fp64=int((g.net.data["fp64"][:len(x)].argmax(1) == y).sum()), predictions_that_differ_fp64=int((o[0].argmax(1) != g.net.data["fp64"][:len(x)].argmax(1).numpy()).sum()))
    if kind in "MS":
        f = OUT / "images" / f"{j['id'].replace(':', '__')}.npy"; f.parent.mkdir(parents=True, exist_ok=True); np.save(f, np.packbits(ok, axis=1)); r["correct_per_image_file"] = str(f)
    if j.get("bits"): r["converter"] = dict(bits=j["bits"], rows_per_conversion="the rows of one core (256)", ranges="largest partial sum per kernel column and core on 512 training images", ranges_sha256=hashlib.sha256(b"".join(k.__repr__().encode() + g.ranges.largest[k].tobytes() for k in sorted(g.ranges.largest, key=repr) if k not in exact)).hexdigest())
    r["sound"] = repeat["differing"] == 0 and not any(r["off_grid_sums"].values())
    r.update(run_s=round(run_s, 1), wall_s=round(run_wall, 1), threads_of_the_reading=lanes, gpu_peak_gb=peak and peak[0], gpu_reserved_gb=peak and peak[1], peak_gb=rss(), group_times=g.times, torch=torch.__version__, cpu=torch.backends.cpu.get_cpu_capability(),
             card=None if DEVICE == "cpu" else torch.cuda.get_device_name(0), card_index=os.environ.get("CUDA_VISIBLE_DEVICES"), code=CODE, key=j["key"], tree_files=TREE, written=time.strftime("%F %T"))
    return r


TREE = os.environ.get("CAMPAIGN_FILES")


def main():
    global CODE
    CODE = code_state(); g0 = doc["groups"][group]; todo = []
    for j in g0["jobs"]:
        f = OUT / "rows" / f"{j['id'].replace(':', '__')}.json"
        if f.exists() and (lambda r: r.get("key") == j["key"] and r.get("tree_files") == TREE and r.get("sound"))(json.loads(f.read_text())): print("have", j["id"], flush=True); continue
        todo.append((j, f))
    if not todo: return 0
    if DEVICE != "cpu":
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ.get("N5_GPU_GB", "36")) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    g = Group(g0, doc["record"]); print(group, g.times, g.facts, flush=True); bad = 0
    def failed(j, f, x):
        write_json(f.with_suffix(".failed.json"), dict(job=j["id"], key=j["key"], card_index=os.environ.get("CUDA_VISIBLE_DEVICES"), device=DEVICE, error=f"{type(x).__name__}: {x}"[:4000], trace="".join(traceback.format_exception(x))[-4000:], code=CODE, time=time.strftime("%F %T")))
        print("FAILED", j["id"], f"{type(x).__name__}: {x}"[:600], flush=True)

    def close(j, f, complete):
        ""
        try: r = complete()
        except Exception as x: failed(j, f, x); return 1
        if not r["sound"]: write_json(f.with_suffix(".unsound.json"), r)
        write_json(f, r); print(j["id"], {k: r.get(k) for k in ("mean", "se", "sd", "correct", "differing_from_the_frozen_record", "training_code", "sound", "run_s", "wall_s", "gpu_peak_gb", "peak_gb")}, r["repeat_on_cpu"], flush=True); return 0 if r["sound"] else 1
    open_ = []
    with cf.ThreadPoolExecutor(1) as beside:
        for j, f in todo:
            try: open_.append((j, f, job(g, j, beside)))
            except Exception as x: bad += 1; failed(j, f, x)
            if DEVICE != "cpu": torch.cuda.empty_cache()
            while len(open_) > 1: bad += close(*open_.pop(0))
        while open_: bad += close(*open_.pop(0))
    return 1 if bad else 0


if __name__ == "__main__": raise SystemExit(main())
