""
import concurrent.futures as cf, functools, glob, hashlib, json, os, resource, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
WT = Path(os.environ["WT"]).resolve()
import mimarsinan, torch
if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
    raise SystemExit(f"REFUSED: mimarsinan is read from {mimarsinan.__file__}, not from {WT}")
from mimarsinan.chip_simulation.array_run import ArrayExecutor, Converter, array_executor, flatten_program, require_comparable, sharing_relation, tiles_read_together, written_copies
from mimarsinan.chip_simulation.array_run import draws as DR
from mimarsinan.mapping.platform.cell_error import declared_cell_error, load_cell_error
from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache

THREADS = int(os.environ.get("N5_THREADS", "4")); torch.set_num_threads(THREADS)
RA = Path("records/e2e/routeb/rows_r20")
ARCHIVE = "/archive/runs/tcad_deployed_20261227/"; EARLY = "records/revision/half_weights/runs/"

PLANS = {
    "W1": (EARLY + "C1.T-INT.b.W1.256x256", "one", "205 cores of 256 x 256"),
    "W05": (EARLY + "C1.T-INT.b.W05.256x256", "one", "86 cores of 256 x 256, half of the weights"),
    "B5L": (ARCHIVE + "routeb_runs_r20/C1.T-INT.b.B5L.256x64", "one", "242 cores of 256 x 64, layers share passes"),
    "B5m": (ARCHIVE + "routeb_runs_r20/C1.T-INT.b.B5m.256x64", "one", "242 cores of 256 x 64, layers in turn"),
    "B0": (ARCHIVE + "routeb_runs_r20/C1.T-INT.b.B0.256x256", "each position", "single pass"),
    "B2": (ARCHIVE + "routeb_runs_r20/C1.T-INT.b.B2.256x256", "each position", "9 passes"),
    "B3": (ARCHIVE + "routeb_runs_r20/C1.T-INT.b.B3.256x256", "each position", "11 passes, some tiles stationary"),
    "L32": (ARCHIVE + "ladder_runs_r20/C1.T-INT.b.L32.256x256", "each position", "33 passes"),
    "B5": (ARCHIVE + "routeb_runs_r20/C1.T-INT.b.B5.256x64", "each position", "197 passes, 242 cores of 256 x 64"),
}
CURVES = {"neurram": dict(description="neurram", curve="one_day"), "hermes_64": dict(description="hermes_64", curve="measured"),
          "neurram_aged": dict(description="neurram", curve="one_day", rewritten_curve="fresh"),
          "neurram_aged_1s": dict(description="neurram", curve="one_day", rewritten_curve="one_second")}
DRIVE = "signed"
if {load_cell_error(n).input_drive for n in ("neurram", "hermes_64")} != {DRIVE}: raise SystemExit("REFUSED: the tree's error descriptions declare another input drive")
DEV = Path("records/revision/noise/probe/flat/dev.pt")
IMAGES, CLASSES, GRID = 5000, 100, 64.0
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _refuse_test_split(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0]).lower(); name = os.path.basename(p)
        if "cifar" in p and (name in ("test", "test_batch") or ".tar" in name):
            raise RuntimeError(f"the test images are locked: refused to open {p}")


sys.addaudithook(_refuse_test_split)


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(data, indent=1, default=str)); os.replace(tmp, path)


def development(permuted):
    ""
    d = torch.load(DEV); x, y = d["x"], d["y"]; assert len(x) == IMAGES
    if permuted:
        p = torch.from_numpy(np.random.default_rng(7).permutation(IMAGES)); x, y = x[p], y[p]
    return x, y


def run_folder(plan):
    w = glob.glob(PLANS[plan][0] + "/*_phased_deployment_run"); assert len(w) == 1, (plan, w); return Path(w[0])


def load_plan(plan):
    w = run_folder(plan); store, name = json.loads((w / "metadata.json").read_text())["hybrid_mapping"]
    return PipelineCache.LOAD_STORE_STRATEGIES[store](name).load(str(w))


class CpuDraws:
    ""
    PACK = 64_000_000

    def __init__(self, threads):
        self.pool = cf.ThreadPoolExecutor(threads); self.cells = 0; self.plan(None, (), [], 0)

    @staticmethod
    def one(shape, key):
        g = torch.Generator(); g.manual_seed(DR.stream_seed(*key)); return torch.randn(tuple(shape), generator=g, dtype=torch.float32)

    @staticmethod
    def fill(out, key):
        g = torch.Generator(); g.manual_seed(DR.stream_seed(*key)); torch.randn(len(out), generator=g, dtype=torch.float32, out=out)

    def plan(self, program, exact, order, ahead):
        self.packs = [[]]; held = 0
        for t in (program.tiles if order else ()):
            if t.layer in exact: continue
            n = int(np.prod(program.blocks[t.block].shape))
            if held + n > self.PACK and self.packs[-1]: self.packs.append([]); held = 0
            self.packs[-1].append((t.event, tuple(program.blocks[t.block].shape), t.stationary)); held += n
        self.order, self.ahead, self.at, self.made, self.where = {v: i for i, v in enumerate(order)}, ahead, -1, {}, {}

    def _draw(self, deployment, load):
        for p, tiles in enumerate(self.packs):
            mine = [(e, s) for e, s, stationary in tiles if not (load and stationary)]
            if not mine: continue
            sizes = [int(np.prod(s)) for _e, s in mine]; buffer = torch.empty(sum(sizes), dtype=torch.float32); at, parts = 0, []
            for (e, s), n in zip(mine, sizes):
                key = (DR.WRITE, deployment, load, e); parts.append(self.pool.submit(self.fill, buffer[at:at + n], key)); self.where[key] = ((deployment, load, p), at, s); at += n
            self.made[(deployment, load, p)] = [buffer, parts, len(mine), None]

    def normal(self, errors, shape, *key):
        self.cells += int(np.prod(shape)); k = self.order.get((key[1], key[2])) if key[0] == DR.WRITE else None
        if k is not None and k + self.ahead > self.at:
            todo = [v for v, i in self.order.items() if self.at < i <= k + self.ahead]; self.at = k + self.ahead
            for v in todo: self._draw(*v)
        found = self.where.pop(key, None)
        if found is None: return self.one(shape, key).to(errors.device)
        name, at, held = found; pack = self.made[name]; assert held == tuple(shape)
        if pack[3] is None:
            for f in pack[1]: f.result()
            pack[3] = pack[0].to(errors.device); pack[0] = None
        out = pack[3][at:at + int(np.prod(shape))].view(shape); pack[2] -= 1
        if not pack[2]: del self.made[name]
        return out


LANE = threading.local()


def draws():
    if not hasattr(LANE, "draws"): LANE.draws = CpuDraws(THREADS)
    return LANE.draws


DR.WriteErrors._normal = lambda self, shape, *key: draws().normal(self, shape, *key)


class CheckedTorch:
    ""
    @staticmethod
    def off_grid():
        if not hasattr(LANE, "off_grid"): LANE.off_grid = {}
        return LANE.off_grid

    def __getattr__(self, name): return getattr(torch, name)

    @staticmethod
    def bmm(a, b):
        out = torch.bmm(a, b); scaled = out * GRID; bad = (scaled != torch.round(scaled)).sum(); k, n = str(out.device), CheckedTorch.off_grid()
        n[k] = n.get(k, 0) + bad; return out

    @staticmethod
    def count(): return {k: int(v) for k, v in CheckedTorch.off_grid().items()}


array_executor.torch = CheckedTorch()


class Net:
    ""

    def __init__(self, label, path=None):
        self.label, self.path = label, path; self.data = None if path is None else torch.load(path, weights_only=False)
        self.record = dict(label=label) if path is None else dict(label=label, file=str(path), file_sha256=sha(path), **self.data["record"])

    def executor(self, mapping, device, **kw):
        if self.data is None: return ArrayExecutor(mapping, device=device, **kw)
        import tuned_program as TP
        return TP.executor(mapping, self.data, device=device, **kw)


def pool_layers(program):
    ""
    return frozenset(program.reduction_layers())


def facts(program):
    copies = written_copies(sharing_relation(program)[0]); cells = {s: sum(int(np.prod(program.blocks[t.block].shape)) for t in program.tiles if t.stationary is s) for s in (True, False)}
    return dict(passes=program.passes, writing_passes=program.writing_passes, tiles=len(program.tiles), stationary_tiles=sum(t.stationary for t in program.tiles), stationary_cells=cells[True], rewritten_cells=cells[False],
                written_copies=[min(v[0] for v in copies.values()), max(v[1] for v in copies.values())], tiles_read_together=tiles_read_together(program)._asdict() if hasattr(tiles_read_together(program), "_asdict") else str(tiles_read_together(program)))


def code_state():
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip(); own = hashlib.sha256()
    for n in ("lib.py", "run.py", "tuned_program.py"): own.update((HERE / n).read_bytes())
    return {"commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"), "changed": git("status", "--porcelain", "--ignore-submodules=all", "--untracked-files=no", "--", "src", "scripts", "tests"), "programs_sha256": own.hexdigest()}
