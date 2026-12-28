""
from __future__ import annotations

import contextlib, copy, ctypes, gc, hashlib, io, json, os, pickle, resource, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP1, EARLY = ROOT / "exploration", ROOT / "half_weights"
E2E = Path("records/e2e")
for p in (str(E2E / "driver"), str(EXP1)):
    if p not in sys.path:
        sys.path.insert(0, p)
import lib as X
import numpy as np
import torch

FIRST, START = "Model Building", "Soft Core Mapping"


RECORDED = {"C1": EARLY / "runs" / "C1.T-INT.b.W05.256x256", "ViT": EARLY / "runs" / "ViT.T-VAL8-INT.b.W05.256x256",
            "S1": EARLY / "rows_failed" / "S1.T-INT.b.W05.256x256.LE_part1" / "run"}
VERIFIED_ROW = {"C1": EARLY / "rows" / "C1.T-INT.b.W05.256x256", "ViT": EARLY / "rows" / "ViT.T-VAL8-INT.b.W05.256x256",
                "S1": E2E / "routeb" / "rows_r20" / "S1.T-INT.b.B0.256x256"}
IMAGES, BATCH = 64, 8


def rss() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)


def release() -> None:
    gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_array(x) -> str:
    x = np.ascontiguousarray(x)
    return hashlib.sha256(str(x.dtype).encode() + str(x.shape).encode() + x.tobytes()).hexdigest()


def code_state() -> dict:
    ""
    s = X.code_state(); own = hashlib.sha256()
    for name in ("lib5.py", "digests.py", "plan_job.py", "prefix.py"):
        own.update((HERE / name).read_bytes())
    return {**{k: s[k] for k in ("commit", "tree", "changed", "files_sha256")}, "exp1_programs_sha256": s["programs_sha256"],
            "programs_sha256": own.hexdigest()}


class Record(dict):
    ""

    def __init__(self, path, **facts):
        super().__init__(facts); self.path = Path(path); self.t0 = time.time(); self["steps_s"], self["peak_gb_after"] = {}, {}

    def save(self):
        self["wall_s"], self["peak_gb"] = round(time.time() - self.t0, 1), rss(); X.write_json(self.path, self)

    def step(self, name, work):
        t = time.time(); self["running"] = name; self.save(); value = work()
        self["steps_s"][name] = round(time.time() - t, 1); self["peak_gb_after"][name] = rss(); self.pop("running"); self.save()
        print(time.strftime("%H:%M:%S"), name, self["steps_s"][name], "s", rss(), "GB", flush=True)
        return value


def document(case, cores: int, order: str, work: Path) -> dict:
    ""
    doc = copy.deepcopy(case.document); pc = doc["platform_constraints"]
    pc.pop("pipelined_multiplexing", None)
    pc.update({"max_schedule_passes": X.PASS_BUDGET, "position_multiplexing": True, "split_wide_layers": True, **X.ORDERS[order]})
    pc["target_overrides"]["cores"]["value"][0]["count"] = int(cores)
    doc.update(generated_files_path=str(work), experiment_name=f"v5_{case.name}_{cores}_{order}")
    return doc


def run_of(key: str) -> Path:
    return next(RECORDED[key].glob("*_deployment_run"))


def session_of(doc: dict):
    ""
    import common, e01_provider, e2e_members
    from mimarsinan.pipelining.session import PipelineSession
    return PipelineSession.from_config(json.loads(json.dumps(doc)), sealed_paths=common.SEALED_PATHS)


def mapped(rec, key: str, doc: dict):
    ""
    import run_row
    from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache
    from mimarsinan.pipelining.core.engine import pipeline_resume
    pipe = session_of(doc).pipeline; pipe.run(stop_step=FIRST)
    src, work = run_of(key), Path(pipe.working_directory); names = [n for n, _ in pipe.steps]; before = names[names.index(FIRST) + 1:names.index(START)]
    meta, mine, copied = json.loads((src / "metadata.json").read_text()), json.loads((work / "metadata.json").read_text()), {}
    for entry in run_row.split_need(pipe, START, pipeline_resume):
        if entry.split(".", 1)[0] in before:
            strategy, name = meta[entry]; p = Path(PipelineCache.LOAD_STORE_STRATEGIES[strategy](name).path(str(src)))
            shutil.copy2(p, work / p.name); mine[entry] = [strategy, name]; copied[entry] = sha_file(p)
    for entry in ("__target_metric",):
        if entry in meta:
            strategy, name = meta[entry]; p = Path(PipelineCache.LOAD_STORE_STRATEGIES[strategy](name).path(str(src))); shutil.copy2(p, work / p.name); mine[entry] = [strategy, name]
    (work / "metadata.json").write_text(json.dumps(mine)); pipe.load_cache()
    if pipe.get_resolved_start_step(START) != START:
        raise SystemExit("REFUSED: the recorded entries do not feed a start at Soft Core Mapping")
    rec["recorded_network"] = {"run": str(src), "copied": copied}
    pipe.run_from(START, stop_step=START)
    return pipe


def entry(pipe, name: str):
    ""
    return pickle.loads((Path(pipe.working_directory) / f"{START}.{name}.pickle").read_bytes())


def images(key: str):
    ""
    import harvest, inventory
    return harvest.e01_inputs(inventory.member(key))


def outputs(program, x: torch.Tensor, batch: int = BATCH) -> np.ndarray:
    ""
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC as A
    run = ValueHybridCoreFlow(program, device=A.device, dtype=A.core_dtype)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        return torch.cat([run(x[i:i + batch].to(A.input_dtype)).double() for i in range(0, len(x), batch)]).numpy()


def difference(a, b) -> dict:
    return {"images": len(a), "outputs": int(a.size), "outputs_differ": int((a != b).sum()), "max_abs_difference": float(np.abs(a - b).max()),
            "classes_differ": int((a.argmax(1) != b.argmax(1)).sum()), "sha256": [sha_array(a)[:16], sha_array(b)[:16]]}
