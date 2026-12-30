""
from __future__ import annotations
import contextlib, copy, ctypes, gc, hashlib, io, json, os, pickle, random, resource, sys, tempfile, time
from pathlib import Path
D = Path(os.environ["D"]); WT = Path(os.environ["WT"]).resolve()
RA = Path("records/e2e")
LA = Path("records/revision/leak_timing_adc")
TPL = Path("records/revision/final_revision/templates/runs")
MNIST = "/work/research/mimarsinan/datasets"
os.environ.setdefault("E2E_ROWS_ROOT", str(D / "tmp/rows")); os.environ.setdefault("E2E_FOOTPRINT_ROOT", str(RA / "routeb/rows_r20"))
sys.path[:0] = [str(RA / "driver"), str(LA / "scripts")]
import numpy as np, torch
import mimarsinan
if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
    raise SystemExit(f"REFUSED: mimarsinan is read from {mimarsinan.__file__}, not from {WT}")


def _refuse_test_split(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0]).lower(); name = os.path.basename(p)
        if ("cifar" in p and (name in ("test", "test_batch") or ".tar" in name)) or ("mnist" in p and name.startswith("t10k")):
            raise RuntimeError(f"the test images are locked: refused to open {p}")


sys.addaudithook(_refuse_test_split)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from mimarsinan.certification import program_check as pc
from mimarsinan.certification.program_check import declaration as pc_declaration
from mimarsinan.certification.randomized import program as RP
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.arms.arm import _patched
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE
from mimarsinan.models.spiking.hybrid import lif_step
from mimarsinan.pipelining.core import simulation_factory as SF
from mimarsinan.pipelining.core.gates.static_program_gate import run_static_program_check
from mimarsinan.pipelining.pipeline_steps.mapping import soft_core_mapping_step as SCM
import torchvision
_MNIST_INIT = torchvision.datasets.MNIST.__init__


def _train_file_only(self, root, train=True, **k):
    ""
    _MNIST_INIT(self, root, train=True, transform=k.get("transform"), download=False)


torchvision.datasets.MNIST.__init__ = _train_file_only
import common, e2e_members, harvest, inventory, r18s, res8, res10, dense

UNNAMED = (ValueError, AssertionError, RuntimeError, KeyError, IndexError, TypeError, ZeroDivisionError, AttributeError, NotImplementedError)
STREAMED, WINDOWED, INTEGRATING = "streamed", "windowed", "integrating"

NETS = {
    "lenet5": (TPL / "tier_0__t0_50_lifs_lenet5_wq_s4_offload", "mnist"),
    "cnn4": (TPL / "tier_0__t0_48_lifs_stream_cnn_wq_s16_offload", "mnist"),
    "cnn8": (TPL / "tier_0__t0_03_lifsync_deepcnn_d8_wq_s16_sched", "mnist"),
    "mlp4": (TPL / "tier_0__t0_46_lifs_deepmlp_d4_wq_s8", "mnist"),
    "mlp8": (TPL / "tier_0__t0_04_lifsync_deepmlp_d8_wq_s32", "mnist"),
    "res8": (D / "nets/res8_streamed", "mnist"),
    "res10": (D / "nets/res10_streamed", "mnist"),
    "dense7": (D / "nets/dense7_synchronized", "mnist"),
    "dense13": (D / "nets/dense13", "cifar100"),
    "resnet18q": (LA / "b_runs/C5_T32_b8/map", "cifar100"),
}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
asha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def release():
    gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str)); os.replace(tmp, path)


def run_folder(net):
    w = sorted(NETS[net][0].glob("*_phased_deployment_run")); assert len(w) == 1, (net, w); return w[0]


def entry(folder, name):
    ""
    store, file = json.loads((folder / "metadata.json").read_text())[name]
    if store == "pickle":
        with open(folder / (file if file.endswith(".pickle") else file + ".pickle"), "rb") as f: return harvest._ProgramUnpickler(f).load()
    if store in ("torch_model", "model"):
        p = folder / (file if file.endswith(".pt") else file + ".pt"); m = torch.load(p, map_location="cpu", weights_only=False); return m[0] if isinstance(m, tuple) else m
    return json.loads((folder / (file if file.endswith(".json") else file + ".json")).read_text())


def document(net, semantics, relays=True, T=None):
    run = run_folder(net); p = run / "_RUN_CONFIG/config.json"
    doc = json.loads((p if p.exists() else NETS[net][0] / "config.json").read_text()); dp, pcs = doc["deployment_parameters"], doc["platform_constraints"]
    dp["spiking_variant"] = "streamed" if semantics == STREAMED else "synchronized"; dp.pop("lif_window_firing", None); dp.pop("lif_per_hop_retiming", None)
    if semantics != STREAMED: dp["lif_window_firing"] = "fire_while_integrating" if semantics == WINDOWED else "integrate_then_emit"
    if not relays: dp["lif_depth_balancing_relays"] = False
    if net in ("res8", "res10", "dense7"): dp["thresholding_mode"] = "<="
    if T: pcs.update(simulation_steps=T, target_tq=T)
    dp.update(nf_scm_parity_samples=0, scm_torch_sim_parity_check=False, onchip_majority_gate=False, capacity_gate=False, host_kernel_evaluation="per_sample", num_workers=0)
    doc.update(device="cpu", start_step=None, stop_step=None); return doc


SCRATCH = []


def pipeline(net, semantics, relays=True, T=None, dither=False):
    ""
    folder = Path(tempfile.mkdtemp(prefix=f"{net}_", dir=D / "tmp")); SCRATCH.append(folder); doc = document(net, semantics, relays, T); doc["generated_files_path"] = str(folder)
    with contextlib.redirect_stdout(io.StringIO()): p = harvest.pipeline_shim(doc, folder)
    if net == "resnet18q" and semantics == STREAMED:
        p.config["membrane_leak"], p.config["membrane_leak_amount"] = "arithmetic_shift", 3
    p.config["device"] = "cpu"; p.config["lif_membrane_readout"] = False
    if dither: p.config["spike_phase_dither"] = True
    if semantics == INTEGRATING: p.config["lif_per_hop_retiming"] = False
    return p


def patch_resnet(ir):
    ""
    par = torch.load(LA / "out/B_params.pt", weights_only=False); P = par["params"]; by = {}
    for c in ir.get_neural_cores():
        if not getattr(c, "_depth_relay", False): by.setdefault(int(c.perceptron_index), []).append(c)
    assert len(by) == len(P)
    for pi, (_W, _b, th) in zip(sorted(by), P):
        for c in by[pi]: c.threshold = type(c.threshold)(th)
    return ir


class _Batches:
    ""

    def __init__(self, net): self.net = net
    def iter_validation_batches(self, n):
        x, y = development(self.net, 128 * n); return [(x[i:i + 128], torch.from_numpy(y[i:i + 128])) for i in range(0, len(x), 128)]


def derive(pipe, net, axons, neurons, *, coalescing=True, relays=True, semantics=STREAMED):
    ""
    model = entry(run_folder(net), "Normalization Fusion.fused_model"); pcs = entry(run_folder(net), "Model Configuration.platform_constraints_resolved")
    core = {"max_axons": int(axons), "max_neurons": int(neurons), "count": 200000, "has_bias": True}
    pcs.update(cores=[core], max_axons=int(axons), max_neurons=int(neurons), allow_coalescing=bool(coalescing), allow_neuron_splitting=True)
    step = SCM.SoftCoreMappingStep(pipe); plan = SCM.DeploymentPlan.of(pipe); quiet = lambda _n: contextlib.nullcontext(); out = []
    with _patched(SCM, "make_basic_trainer", lambda *_a, **_k: _Batches(net)), _patched(SCM, "require_cycle_windows", SCM.require_cycle_windows if relays else (lambda *_a, **_k: None)), contextlib.redirect_stdout(io.StringIO()):
        for limits in (True, False):
            m = copy.deepcopy(model); mapping, bias, bits, q = step._prepare_mapping(m, pcs, plan, phase=quiet, report=False)
            if not limits: mapping = SCM.IRMapping(q_max=q, firing_mode=pipe.config["firing_mode"], max_axons=None, max_neurons=None, allow_coalescing=False, hardware_bias=bias)
            out.append(step._derive_ir(m, mapping, plan, pcs, bits, phase=quiet, report=False)[0])
    if net == "resnet18q" and semantics == STREAMED: out = [patch_resnet(i) for i in out]
    return out[0], out[1], pcs


def development(net, n=None):
    ""
    if NETS[net][1] == "cifar100":
        x, y = harvest.e01_inputs(inventory.member("C5")); return x[:n], np.asarray(y)[:n]
    full = torchvision.datasets.MNIST(root=MNIST, train=True, download=False)
    val = torch.utils.data.random_split(range(len(full)), (57000, 3000), generator=torch.Generator().manual_seed(0))[1]
    j = torch.tensor(list(val)[:n]); return (full.data[j].float() / 255).unsqueeze(1), full.targets[j].numpy()


def flow_of(pipe, program, device="cpu", transfer=None):
    flow = SF.build_spiking_hybrid_flow(pipe, program, device=device).eval()
    if transfer is not None: flow.pass_transfer = transfer
    return flow


def outputs(flow, program, x, device="cpu", batch=250):
    ""
    seg = [s for s in program.stages if s.kind == "neural"]; O, L = [], []
    host_after = set()
    for s in program.stages[program.stages.index(seg[-1]):]:
        if s.kind != "neural": host_after |= {int(r.node_id) for r in np.asarray(s.compute_op.input_sources, dtype=object).ravel() if hasattr(r, "node_id")}
    host_after |= {int(r.node_id) for r in np.asarray(program.output_sources, dtype=object).ravel() if hasattr(r, "node_id")}
    for i in range(0, len(x), batch):
        nodes = {}
        def record(stage, counts):
            for sl in stage.output_map:
                if int(sl.node_id) in host_after: nodes[int(sl.node_id)] = counts[:, sl.offset:sl.offset + sl.size].detach().to(torch.int32).cpu()
        flow.stage_count_recorder = record
        with torch.no_grad(): O.append(flow(x[i:i + batch].to(device)).detach().double().cpu().numpy())
        L.append(nodes)
    return np.concatenate(O), {k: torch.cat([n[k] for n in L]).numpy() for k in L[0]}


def last_layer(ir, nodes):
    ""
    from mimarsinan.certification.randomized.executors import per_neuron
    placed = per_neuron(ir, {k: torch.from_numpy(v) for k, v in nodes.items()}); return {k: v.numpy() for k, v in placed.items()}
