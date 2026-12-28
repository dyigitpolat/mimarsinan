""
import sys, json, io, os, warnings, contextlib, time
from pathlib import Path
WT = os.environ["WT"]; sys.path[:0] = [WT + "/scripts", WT + "/src"]
import torch, torchvision, scaling_ladder as ladder
from mimarsinan.deployment_record.introspection import scaling_ladder as LD
from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING
from mimarsinan.mapping.verification.onchip_fraction import estimate_onchip_fractions
from mimarsinan.pipelining.core.platform_constraints_resolver import build_platform_constraints_resolved as resolve
from mimarsinan.torch_mapping.converter import convert_torch_model
torch.manual_seed(0); shape = (3, 32, 32)
with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter("ignore"); flow = convert_torch_model(torchvision.models.resnet18().eval(), shape, 1000, packaging=MVM_PACKAGING, strict=False).eval(); params, macs, ops = estimate_onchip_fractions(flow, shape, 1000, metrics=("params", "macs", "ops"))
net = LD.LadderNetwork(name="resnet18", mapper_repr=flow.get_mapper_repr(), resolution=shape, total_params=float(sum(p.numel() for p in flow.parameters())), host_census={"host_macs": macs.host, "onchip_macs": macs.onchip, "compute_op_count": ops.host, "host_params": params.host, "onchip_params": params.onchip}, conversion=LD.certificate_record(getattr(flow, "conversion_certificate", None)))
base = dict(weight_bits=8, activation_bits=8, core_semantics="mvm", allow_coalescing=True, allow_neuron_splitting=True, allow_scheduling=True, max_schedule_passes=200000, platform_physics_profile="generic_estimated_22nm")
ONCHIP = dict(onchip_arithmetic={"classes": ["L", "E"], "lanes_per_core": 1, "lane_block": "ng45_os_lane"}, readout_law={"adc_bits": 32, "mult_bits": 24, "output_law": "identity", "range": "calibrated"})
VAR = {"unrolled, host ReLU (as drawn)": {}, "one copy, layers in turn, host ReLU": dict(position_multiplexing=True), "one copy, layers in turn, ReLU and additions on cores": dict(position_multiplexing=True, **ONCHIP),
       "one copy, layers share passes, ReLU and additions on cores": dict(position_multiplexing=True, pipelined_multiplexing=True, split_wide_layers=True, **ONCHIP)}
out = []
for name, keys in VAR.items():
    for rows, budgets in ((8192, (9, 36, 64, 81, 100)),):
        for C in budgets:
            t = time.time(); r = dict(variant=name, rows=rows, cores=C)
            try:
                pl = resolve({**base, **keys, "cores": [{"max_axons": rows, "max_neurons": 64, "count": C, "has_bias": True}]}); cen = LD.shape_census(net, pl); tiles = LD.packed_tiles(cen, pl); s = LD.schedule_program(net, cen, pl, ladder.program_facts, tiles=tiles); r["segments"] = cen.segments
                if s.refusal is not None: r["refusal"] = str(s.refusal)[:300]
                else: p = LD.price_scheduled(net, cen, s, {**pl, "inference_batch_K": 8}); r.update(passes=p.passes, loads=p.written_passes, bytes_per_batch=p.period_bytes, tiles=p.packed_tiles, cores_loaded=getattr(p, "packed_tiles", None))
            except Exception as e: r["error"] = f"{type(e).__name__}: {e}"[:300]
            r["wall_s"] = round(time.time() - t, 1); out.append(r); print(r, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
