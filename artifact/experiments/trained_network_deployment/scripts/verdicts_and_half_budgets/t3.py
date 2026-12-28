""
from __future__ import annotations
import hashlib, json, os, subprocess, time
from pathlib import Path
R = Path("records/revision"); T3 = R / "core_budgets"
A12 = Path("records/12_tcad_readiness"); E2E = A12 / "e2e"; DRIVER = E2E / "driver"
ROWS_R20, ROWS_AT, EARLY = E2E / "routeb" / "rows_r20", E2E / "tlif_tuned" / "rows_r20", R / "half_weights"
OLD_RUNS = Path("/archive/runs/tcad_deployed_20261227/routeb_runs_r20")
LIF_RUNS = Path("/scratch/tcad/cut/tread_lock/programs")
WT, ROOT, RECORD = Path(os.environ["WT"]).resolve(), Path(os.environ["ROOT"]).resolve(), (T3 / "out/run").resolve()
COMMIT, TAG = "0ed6a3907ed0a0133870fe251fc02768fea5ea16", "tcad-rework-freeze-rc3"


NETWORKS = [("ResNet-18 x1", "C1.T-INT.b", ("B5", "B5m", "B5u", "B5L"), "256x64"), ("ResNet-18 x1/sqrt2", "C2.T-INT.b", ("B5", "B5m", "B5u", "B5i"), "256x64"),
            ("ResNet-18 x1/2", "C3.T-INT.b", ("B5", "B5m", "B5u", "B5L"), "256x64"), ("ResNet-18 x1/(2 sqrt2)", "C4.T-INT.b", ("B5", "B5m", "B5u", "B5i"), "128x64"),
            ("ResNet-18 x1/4", "C5.T-INT.b", (), None), ("ResNet-10 x1", "R10w100.T-INT.b", ("B5", "B5m", "B5u", "B5i"), "256x64"), ("ResNet-10 x1/2", "R10w050.T-INT.b", ("B5", "B5m", "B5u", "B5i"), "128x64"),
            ("DenseNet-BC", "S1.T-INT.b", (), None), ("PyramidNet-110", "S4.T-INT.b", (), None), ("ViT-Lite-7/4, attention on the host CPU", "ViT.T-VAL8-INT.b", (), None),
            ("ViT-Lite-7/4, attention on cores", "ViT.T-VAL8-OP.b-op", (), None), ("ResNet-18 x1 LIF, as converted", "C1.T-LIF.a", (), None), ("ResNet-18 x1 LIF, fine-tuned", "C1.T-LIF.at", (), None)]
NEW_BUILD = "C1.T-LIF.a.W05c.256x256"


EXTRA = [("ResNet-18 x1", "C1.T-INT.b.W1.256x256"), ("ResNet-18 x1 LIF, fine-tuned", "C1.T-LIF.at.W05.256x256"), ("ResNet-18 x1/4 LIF, as converted", "C5.T-LIF.a.W05.256x256"), ("ResNet-18 x1/4 LIF, as converted", "C5.T-LIF.a.W05c.256x256"),
         ("ResNet-18 x1/4 LIF, fine-tuned", "C5.T-LIF.at.W05.256x256"), ("ResNet-18 x1/4 LIF, fine-tuned", "C5.T-LIF.at.W05c.256x256")]


def cells():
    ""
    out = {}
    for name, stem, chip, geo in NETWORKS:
        lif, pyr = ".T-LIF." in stem, stem.startswith("S4")
        k = f"{stem}.B0.256x256"
        rec, runs = (EARLY / "rows" / k, EARLY / "runs" / k) if pyr else ((ROWS_AT if stem.endswith(".at") else ROWS_R20) / k, (LIF_RUNS if lif else OLD_RUNS) / k)
        out[k] = {"network": name, "column": "M", "record": rec, "run": runs, "kind": "early" if pyr else "old"}
        k = f"{stem}.{'W05c' if lif else 'W05'}.256x256"
        out[k] = {"network": name, "column": "Half", "record": EARLY / "rows" / k, "run": EARLY / "runs" / k, "kind": "new" if k == NEW_BUILD else "early"}
        for b in chip:
            k = f"{stem}.{b}.{geo}"; out[k] = {"network": name, "column": "Chip", "record": ROWS_R20 / k, "run": OLD_RUNS / k, "kind": "old"}
    for name, k in EXTRA: out[k] = {"network": name, "column": "not in the table", "record": EARLY / "rows" / k, "run": EARLY / "runs" / k, "kind": "early"}
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


def write(p, o):
    p = Path(p); t = p.with_suffix(p.suffix + ".tmp"); t.write_text(json.dumps(o, indent=1, default=str)); os.replace(t, p)


def tree_state():
    git = lambda *a: subprocess.run(["git", "--no-optional-locks", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    s = {"tree": str(WT), "commit": git("rev-parse", "HEAD"), "tags": git("tag", "--points-at", "HEAD").split(), "changed_files": git("status", "--porcelain", "--untracked-files=no").splitlines()}
    s["frozen"] = s["commit"] == COMMIT and TAG in s["tags"] and not s["changed_files"]
    if ROOT == RECORD and not s["frozen"]: raise SystemExit(f"REFUSED: a run of record needs the tag {TAG} at {COMMIT} and an unchanged tree: {s}")
    import mimarsinan
    if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep): raise SystemExit(f"REFUSED: mimarsinan from {mimarsinan.__file__}")
    return s


def scripts(): return {p.name: sha(p) for p in sorted((T3 / "scripts").glob("*.py"))}


class Census:
    ""
    def __init__(self): self.x, self.y, self.installed = [], [], False

    def install(self):
        import torch
        import mimarsinan.pipelining.core.gates.value_gates as VG, mimarsinan.pipelining.core.simulation_factory as SF
        run = SF.run_hcm_spiking_test

        def kept(pipeline, flow, **k):
            self.x.clear(); self.y.clear()
            def hook(_m, args, out): self.x.append(args[0].detach().cpu().clone()); self.y.append(out.detach().cpu().double().clone())
            h = flow.register_forward_hook(hook)
            try: return run(pipeline, flow, **k)
            finally: h.remove()
        SF.run_hcm_spiking_test = kept; VG.run_hcm_spiking_test = kept; self.installed = True

    def save(self, out):
        import numpy as np, torch
        if not self.y: return {"images": 0}
        y = torch.cat([v.reshape(v.shape[0], -1) for v in self.y]).numpy(); x = torch.cat(self.x)
        np.save(Path(out) / "census_outputs.npy", y); np.save(Path(out) / "census_input_sha.npy", np.array([hashlib.sha256(v.numpy().astype("float32").tobytes()).hexdigest() for v in x]))
        return {"images": int(len(y)), "batches": [int(len(v)) for v in self.y][:3]}


def differ(a, b):
    import numpy as np
    return {"images": int(len(a)), "outputs": int(a.size), "outputs_differ": int((a != b).sum()), "max_abs_delta": float(np.abs(a - b).max()) if a.size else 0.0, "classes_differ": int((a.argmax(1) != b.argmax(1)).sum())}
