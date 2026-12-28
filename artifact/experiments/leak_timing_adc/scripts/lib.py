""
import hashlib, json, os, resource, sys, time
from pathlib import Path
D = Path(os.environ["D"]); WT = Path(os.environ["WT"]).resolve()
RA = Path("records/e2e")
os.environ.setdefault("E2E_ROWS_ROOT", str(D / "tmp/rows")); os.environ.setdefault("E2E_FOOTPRINT_ROOT", str(RA / "routeb/rows_r20"))
sys.path.insert(0, str(RA / "driver"))
import numpy as np, torch
import mimarsinan
if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
    raise SystemExit(f"REFUSED: mimarsinan is read from {mimarsinan.__file__}, not from {WT}")


def _refuse_test_split(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0]).lower(); name = os.path.basename(p)
        if "cifar" in p and (name in ("test", "test_batch") or ".tar" in name):
            raise RuntimeError(f"the test images are locked: refused to open {p}")


sys.addaudithook(_refuse_test_split)
import common, harvest, inventory, e2e_members
from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
asha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str)); os.replace(tmp, path)


def tree_state():
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "changed": git("status", "--porcelain", "--ignore-submodules=all", "--untracked-files=no", "--", "src")}


def run_folder(parent):
    w = sorted(Path(parent).glob("*_phased_deployment_run")); assert len(w) == 1, (parent, w); return w[0]


def entry(folder, name):
    ""
    store, file = json.loads((folder / "metadata.json").read_text())[name]
    if store == "pickle":
        with open(folder / (file if file.endswith(".pickle") else file + ".pickle"), "rb") as f: return harvest._ProgramUnpickler(f).load()
    if store in ("torch_model", "model"):
        p = folder / (file if file.endswith(".pt") else file + ".pt"); m = torch.load(p, map_location="cpu", weights_only=False); return m[0] if isinstance(m, tuple) else m
    return PipelineCache.LOAD_STORE_STRATEGIES[store](file).load(str(folder))


def shim(config, name):
    ""
    import tempfile
    return harvest.pipeline_shim(config, Path(tempfile.mkdtemp(prefix=name + "_", dir=D / "tmp")))


def development(member="C1"):
    ""
    return harvest.e01_inputs(inventory.member(member))
