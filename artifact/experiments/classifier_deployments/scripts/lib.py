""
from __future__ import annotations

import contextlib, copy, functools, glob, hashlib, io, json, math, os, resource, sys, time, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path(os.environ["WT"]).resolve()
sys.path[:0] = [str(WT / "scripts"), str(WT / "tests")]
import mimarsinan

if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
    raise SystemExit(f"REFUSED: mimarsinan is read from {mimarsinan.__file__}, not from {WT}")
import numpy as np
import torch
import scaling_ladder as SL
from mimarsinan.deployment_record.introspection import scaling_ladder as LD

torch.set_num_threads(1)
CMP = Path("/work/baselines/models/cmp")
COMPILERS = HERE.parent / "published_compilers"
BUILDER_KWARGS = {"googlenet": {"aux_logits": False, "init_weights": True}, "inception_v3": {"aux_logits": False, "init_weights": True}}
CHIP, NEURRAM = "generic_estimated_22nm", "neurram"
CLASSES = 1000
PASS_BUDGET = 1 << 17
LAW = {"adc_bits": 32, "mult_bits": 24, "range": "calibrated"}
T0 = time.time()


def rss() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)


def release() -> None:
    ""
    import ctypes, gc
    gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)


class Record(dict):
    ""

    def __init__(self, path, **facts):
        super().__init__(facts); self.path = Path(path); self["steps"] = {}; self["peak_gib_after"] = {}

    def save(self):
        self["wall_s"], self["peak_gib"] = round(time.time() - T0, 1), rss()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(self, indent=1, sort_keys=True, default=str)); os.replace(tmp, self.path)

    def step(self, name, work):
        t = time.time(); self["running"] = name; self.save(); value = work()
        self["steps"][name] = round(time.time() - t, 1); self["peak_gib_after"][name] = rss(); self.pop("running", None); self.save()
        print(time.strftime("%H:%M:%S"), name, self["steps"][name], "s", rss(), "GiB", flush=True)
        return value


def quiet(work):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return work()


def digest(state) -> str:
    ""
    h = hashlib.sha256()
    for k, v in state.items():
        if torch.is_tensor(v) and v.is_floating_point():
            t = v.detach().contiguous()
            for b in (k.encode(), str(t.dtype).encode(), str(tuple(t.shape)).encode(), t.numpy().tobytes()):
                h.update(b)
    return h.hexdigest()


def load_network(name: str, side: int):
    ""
    import torchvision
    sf = sorted(glob.glob(f"{CMP}/{name}_s*.state.pt"))[0]; meta = json.loads(Path(sf.replace(".state.pt", ".meta.json")).read_text())
    model = quiet(lambda: torchvision.models.get_model(name, weights=None, **BUILDER_KWARGS.get(name, {}))).eval()
    model.load_state_dict(torch.load(sf, map_location="cpu", weights_only=True), strict=True)
    found = digest(model.state_dict())
    if found != meta["witness_float32_digest"]:
        raise SystemExit(f"REFUSED: the weights of {name} are not the census's")
    facts = {"state_file": sf, "weights_digest": found, "params": sum(p.numel() for p in model.parameters()), "repairs": []}
    if name.startswith("vgg") and side == 32:
        fc = model.classifier[0]; n = torch.nn.Linear(512, fc.out_features)
        n.weight.data = fc.weight.data.double().view(-1, 512, 49).sum(2).float(); n.bias.data = fc.bias.data.clone()
        model.classifier[0] = n; model.avgpool = torch.nn.Identity(); facts["repairs"].append("E1")
    return model, facts


@functools.lru_cache(maxsize=1)
def _results() -> dict:
    return json.loads((COMPILERS / "results.json").read_text())["networks"]


def export_of(name: str, side: int) -> str:
    ""
    entry = _results()[name]["32" if side == 32 else "full"]
    return entry.get("export") or entry["pimcomp_element"]["export"]


def exact_outputs(stem: str, at: list) -> np.ndarray:
    ""
    import subprocess
    out = HERE / "tmp" / f"exact_{stem}_{os.getpid()}.npy"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(["/work/baselines/venv/bin/python", "-B", str(HERE / "eval64.py"), stem, ",".join(map(str, at)), str(out)], check=True, env=env)
    value = np.load(out); out.unlink(); return value


def images(side: int, count: int) -> torch.Tensor:
    ""
    path = COMPILERS / "inputs" / f"inputs_s{side}.npy"
    if path.exists():
        return torch.from_numpy(np.load(path, mmap_mode="r")[:count].copy())
    x = torch.rand(200, 3, side, side, generator=torch.Generator().manual_seed(20261120))
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - mean) / std)[:count].clone()


def chip(name: str, **declared) -> dict:
    ""
    return dict(SL.resolved_platform(name, "declared", None, {"max_schedule_passes": PASS_BUDGET, "split_wide_layers": True, **declared}))


def convert(model, side: int):
    from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING
    from mimarsinan.torch_mapping.converter import convert_torch_model
    return quiet(lambda: convert_torch_model(model, (3, side, side), CLASSES, device="cpu", packaging=MVM_PACKAGING, strict=False).eval())


def ladder_network(name: str, flow, side: int):
    from mimarsinan.mapping.verification.onchip_fraction import estimate_onchip_fractions
    p, m, o = quiet(lambda: estimate_onchip_fractions(flow, (3, side, side), CLASSES, metrics=("params", "macs", "ops")))
    return LD.LadderNetwork(name=name, mapper_repr=flow.get_mapper_repr(), resolution=(3, side, side),
                            total_params=float(sum(x.numel() for x in flow.parameters())),
                            host_census={"host_macs": m.host, "onchip_macs": m.onchip, "compute_op_count": o.host, "host_params": p.host, "onchip_params": p.onchip},
                            conversion=LD.certificate_record(getattr(flow, "conversion_certificate", None)))


def plan(rec, key, network, platform):
    ""
    out = rec.setdefault("plan", {}).setdefault(key, {})
    cores = sum(int(c["count"]) for c in platform["cores"])

    def work(clock):
        clock.enter("layout"); census = rec.step(f"layout {key}", lambda: LD.shape_census(network, platform))
        clock.enter("pack"); tiles = rec.step(f"pack {key}", lambda: LD.packed_tiles(census, platform))
        clock.enter("schedule"); return census, tiles, rec.step(f"schedule {key}", lambda: LD.schedule_program(network, census, platform, SL.program_facts, tiles=tiles))
    done, mark = SL.attempt(None, work)
    if mark is not None or done[2].refusal is not None:
        out.update(mapped=False, refusal=mark["refusal"] if mark is not None else {**done[2].refusal, "stage": "schedule"}); rec.save(); return None
    census, tiles, scheduled = done
    passes = scheduled.noc.pass_programs
    out.update(mapped=True, cores=cores, cores_for_one_pass=tiles, passes=len(passes), writing_passes=sum(not p.resident for p in passes),
               most_cores_in_a_pass=max(int(p.tiles) for p in passes), softcores=len(census.softcores), axons=sum(int(s.input_count) for s in census.softcores), neurons=sum(int(s.output_count) for s in census.softcores), segments=census.segments, weight_cells=census.logical_cells,
               programmed_cells=census.as_mapped_cells)
    rec.save(); return scheduled


def quantized_flow(model, side: int, platform: dict, calibration: int, seed: int = 0):
    ""
    from mimarsinan.mapping.lanes.model_lanes import install_planned_lanes, lane_absorbed
    from mimarsinan.mapping.support.core_types import install_layer_weight_bits
    from mimarsinan.mapping.support.grid_declarations import ParameterGrids
    from mimarsinan.pipelining.pipeline_steps.quantization.boundary_quantization_step import calibrate_boundary_scales, install_boundary_quantizers
    from mimarsinan.pipelining.pipeline_steps.quantization.declared_state import declare_entry_state, declare_readout_state
    from mimarsinan.pipelining.pipeline_steps.quantization.readout_law_step import ReadoutLawStep, calibrate_readout_quantizers, install_readout_quantizers
    from mimarsinan.torch_mapping.encoding_layers import segment_entry_perceptrons
    from mimarsinan.transformations.normalization_aware_perceptron_quantization import NormalizationAwarePerceptronQuantization
    from mimarsinan.transformations.normalization_fusion import fuse_into_perceptron
    flow = convert(model, side)
    for p in flow.get_perceptrons():
        fuse_into_perceptron(p, device="cpu")
    perceptrons, bits, batches = list(flow.get_perceptrons()), int(platform["activation_bits"]), [images(side, calibration)]
    absorbed = lane_absorbed(flow, platform)
    entries = list(segment_entry_perceptrons(flow.get_mapper_repr(), absorbed))
    grids = install_boundary_quantizers(entries, bits); calibrate_boundary_scales(flow, entries, grids, batches)
    quantizers = install_readout_quantizers(perceptrons, bits); lanes = install_planned_lanes(flow, platform, bits)
    absorbed = lane_absorbed(flow, platform)
    if lanes is None:
        calibrate_readout_quantizers(flow, perceptrons, quantizers, batches, platform=platform, absorbed=absorbed)
    else:
        every = quantizers + [q for _, q in lanes]
        for q, value in zip(every, ReadoutLawStep._calibrated(flow, perceptrons, every, batches, lanes, absorbed)):
            q.calibrate(value)
    declare_entry_state(flow, entries, grids, platform); declare_readout_state(flow, perceptrons, quantizers, platform, lanes or [])
    width = int(platform["weight_bits"]); install_layer_weight_bits(flow, platform)
    declared = ParameterGrids.from_config(platform)
    projection = NormalizationAwarePerceptronQuantization(width, "cpu", rate=1.0, fractional_scale=declared.fractional_scale, float_bias=declared.law_bias)
    for p in perceptrons:
        projection.transform(p)
    flow.get_mapper_repr().assign_perceptron_indices()
    return flow


def integer_ir(flow, platform: dict, limited: bool):
    ""
    from mimarsinan.mapping.export.chip_quantize import quantize_ir_graph
    from mimarsinan.mapping.export.law_solver import install_readout_laws
    from mimarsinan.mapping.ir_mapping_class import IRMapping
    from mimarsinan.mapping.latency.ir import IRLatency
    from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
    from mimarsinan.mapping.support.bias_drive import install_bias_row_drives
    from mimarsinan.mapping.support.boundary_grids import install_boundary_grids
    from mimarsinan.mapping.support.core_types import bind_core_types, check_core_codes
    from mimarsinan.mapping.support.grid_declarations import ParameterGrids
    from mimarsinan.mapping.support.host_kernel_evaluation import declare_host_kernel_evaluation
    from mimarsinan.mapping.support.wide_layers import WideLayerSplit
    from mimarsinan.transformations.quantization_bounds import quantization_bounds
    bits = int(platform["weight_bits"]); g = resolve_platform_mapping_params(list(platform["cores"]), allow_coalescing=bool(platform.get("allow_coalescing")))
    limits = dict(max_axons=g.effective_max_axons, max_neurons=g.effective_max_neurons, allow_coalescing=g.allow_coalescing, wide_layers=WideLayerSplit.of(platform)) if limited \
        else dict(max_axons=None, max_neurons=None, allow_coalescing=False)
    ir = IRMapping(q_max=quantization_bounds(bits)[1], firing_mode="Default", hardware_bias=g.hardware_bias, **limits).map(flow.get_mapper_repr())
    bind_core_types(ir, flow, platform); install_boundary_grids(ir, flow, quantizer_state=platform.get("quantizer_state")); install_bias_row_drives(ir, flow)
    quantize_ir_graph(ir, bits, weight_quantization=True, grids=ParameterGrids.from_config(platform)); IRLatency(ir).calculate()
    inputs = install_readout_laws(ir, flow, platform, weight_quantization=True, weight_bits=bits)
    if bind_core_types(ir, flow, platform):
        check_core_codes(ir)
    declare_host_kernel_evaluation(ir, "per_sample")
    return ir, inputs


def real_ir(flow, platform: dict, limited: bool = True):
    from mimarsinan.mapping.ir_mapping_class import IRMapping
    from mimarsinan.mapping.latency.ir import IRLatency
    from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
    from mimarsinan.mapping.support.host_kernel_evaluation import declare_host_kernel_evaluation
    from mimarsinan.mapping.support.wide_layers import WideLayerSplit
    g = resolve_platform_mapping_params(list(platform["cores"]), allow_coalescing=bool(platform.get("allow_coalescing")))
    limits = dict(max_axons=g.effective_max_axons, max_neurons=g.effective_max_neurons, allow_coalescing=g.allow_coalescing, wide_layers=WideLayerSplit.of(platform)) if limited \
        else dict(max_axons=None, max_neurons=None, allow_coalescing=False)
    flow.get_mapper_repr().assign_perceptron_indices()
    ir = IRMapping(q_max=float(2 ** (int(platform["weight_bits"]) - 1) - 1), firing_mode="Default", hardware_bias=g.hardware_bias, **limits).map(flow.get_mapper_repr())
    IRLatency(ir).calculate(); declare_host_kernel_evaluation(ir, "per_sample")
    return ir


def build(ir, platform):
    from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline
    return quiet(lambda: build_hybrid_mapping_for_pipeline(ir, platform))


def cross_two_inputs(stage) -> str:
    ""
    for at, core in enumerate(stage.hard_core_mapping.cores):
        grid = np.asarray(core.get_core_matrix()); rows = [a for a in range(len(core.axon_sources)) if not core.axon_sources[a].is_off_ and np.any(grid[a] != 0)]
        for a, b in zip(rows, rows[1:]):
            if core.axon_sources[a] != core.axon_sources[b] and np.any(grid[a] != grid[b]) and not core.axon_sources[a].is_always_on_ and not core.axon_sources[b].is_always_on_:
                core.axon_sources[a], core.axon_sources[b] = core.axon_sources[b], core.axon_sources[a]; core._axon_source_spans = None
                return f"last neural stage, core {at}: the sources of rows {a} and {b} are exchanged"
    raise SystemExit("no core can take the fault")


def executor():
    from mimarsinan.certification.program_check.source_run import DeployedExecutor
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC
    return DeployedExecutor(lambda program: ValueHybridCoreFlow(program, device=VALUE_ARITHMETIC.device, dtype=VALUE_ARITHMETIC.core_dtype))


def outputs(program, x: torch.Tensor, batch: int) -> np.ndarray:
    ""
    from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
    from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC
    run = ValueHybridCoreFlow(program, device="cpu", dtype=VALUE_ARITHMETIC.core_dtype)
    with torch.no_grad():
        return np.concatenate([run(x[i:i + batch].double()).numpy().reshape(len(x[i:i + batch]), -1) for i in range(0, len(x), batch)])
