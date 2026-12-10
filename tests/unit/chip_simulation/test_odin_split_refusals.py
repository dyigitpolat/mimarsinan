"""At the ODIN target: what the FPGA back end runs of a split program, and the two splits it refuses by name.

Every program here is declared by the target bundle ``odin`` (one 256-row core of 256 neurons with a sign per axon
row, so 127 logical inputs beside the bias row, 4-bit weights, per-event firing on an 8-bit saturating membrane, no
coalescing), with more cores of that type where a split needs them (the bundle's notes: a multi-core study declares
the core count). The IR is mapped at the declared geometry and packed by the toolchain's packer, the per-event guard
runs where the executor is built, and the static check reads the program under the declaration the bundle gives.

- A hidden layer split by the packer (output tiles) passes the guard and the check, and runs the unsplit outputs;
  on the FPGA back end's own declaration of the core (``STOCK_FABRIC``) the bundle freezer's cycle-accurate twin
  reproduces its HCM reference record exactly.
- Two weight blocks on one core are refused by the guard and flagged by the check.
- A readout layer split across cores is refused when the bundle is frozen (``program_freeze.readout_core_of``), and
  so is a program of two neural segments (``ProgramFreezer._require_one_neural_stage``).
- A wide fan-in is refused by name by the mapper under ODIN's ``allow_coalescing: false``; built with coalescing
  declared, or mutated into an ODIN program, a fan-in fragment is refused by the guard and flagged by the check.
"""

from __future__ import annotations

import copy

import pytest
import torch

from mimarsinan.certification.program_check import check_deployment
from mimarsinan.certification.program_check.declaration import declaration_from_config
from mimarsinan.certification.program_check.report import ESTABLISHED, FAILED
from mimarsinan.certification.record_certificates import certify_run_records
from mimarsinan.chip_simulation.deployment_contract import SpikingDeploymentContract
from mimarsinan.chip_simulation.odin_fpga.records import BACKEND_NAME
from mimarsinan.chip_simulation.odin_hacc.program_freeze import (
    OdinHaccExportRefusal, ProgramFreezer, readout_core_of,
)
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.mapping.export.odin_gen.passthrough import STOCK_FABRIC
from mimarsinan.mapping.packing.hybrid_build_pool import build_hybrid_hard_core_mapping
from mimarsinan.mapping.platform.mapping_structure import WideFanInUnsupportedError
from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
from mimarsinan.mapping.platform.target_bundles import get_target_bundle
from mimarsinan.models.spiking.serial import MappingTransformRefusalError
from mimarsinan.pipelining.core.simulation_factory import assert_spike_parity_or_raise

from unit.certification.program_check import per_event_vehicles as PV

ODIN = dict(get_target_bundle("odin").values)
#: ODIN's soma law as the bundle states it (the backend's ``stock_core_spec`` resolves the same keys).
LAW = SomaLaw.resolve({key: ODIN[key] for key in ("spiking_family", "spiking_variant", "firing_mode",
                                                  "thresholding_mode", "firing_granularity", "membrane_bits")})
#: Two on-chip layers below ODIN's 127 logical inputs, the hidden one wider than the split cores.
WIDTHS = (8, 100, 60, 6)


def odin_cores(*, max_neurons=None, count: int = 8):
    core = dict(ODIN["cores"][0], count=count)
    if max_neurons is not None:
        core["max_neurons"] = max_neurons
    return (core,)


def odin_ir(rep, *, allow_coalescing: bool = ODIN["allow_coalescing"]):
    """The IR at ODIN's declared geometry (``resolve_platform_mapping_params``, as Soft Core Mapping reads it)."""
    params = resolve_platform_mapping_params(list(odin_cores()), allow_coalescing=allow_coalescing)
    return PV.integer_ir(rep, max_axons=params.effective_max_axons, max_neurons=params.effective_max_neurons,
                         bits=ODIN["weight_bits"], allow_coalescing=allow_coalescing)


def odin_check(program, ir, cores):
    declaration = declaration_from_config({**ODIN, "simulation_steps": PV.T}, cores=cores)
    return check_deployment(program, ir_graph=ir, declaration=declaration)


def _segment(program):
    return next(s for s in program.stages if s.kind == "neural").hard_core_mapping


def test_the_law_and_the_declaration_are_odins():
    assert LAW.is_per_event and LAW.membrane_arithmetic == "saturating_unsigned" and LAW.membrane_bits == 8
    assert ODIN["allow_coalescing"] is False and ODIN["cores"][0]["weight_sign_granularity"] == "per_axon"
    declaration = declaration_from_config({**ODIN, "simulation_steps": PV.T}, cores=odin_cores())
    assert declaration.firing_granularity == "per_event" and declaration.semantics == "streamed_lif"


@pytest.fixture(scope="module")
def odin_programs():
    ir = odin_ir(PV.chain(WIDTHS))
    whole = PV.pack(ir, odin_cores(), splitting=False)
    split = PV.pack(ir, odin_cores(max_neurons=32), splitting=True)
    readout_split = PV.pack(ir, odin_cores(max_neurons=4, count=40), splitting=True)
    return ir, whole, split, readout_split


def test_a_hidden_layer_split_across_odin_cores_runs_and_is_established(odin_programs):
    ir, whole, split, _ = odin_programs
    fragments = [r for _, _, r in PV.placements(split) if r.get("split_group_id") is not None]
    assert {r["ir_node_id"] for r in fragments} and len(_segment(split).cores) > len(_segment(whole).cores)
    for program, cores in ((whole, odin_cores()), (split, odin_cores(max_neurons=32))):
        report = odin_check(program, ir, cores)
        assert report.results["H7"].status == ESTABLISHED and report.established("theorem1"), report.theorem1
        assert readout_core_of(program, _segment(program), classes=WIDTHS[-1]) >= 0
    torch.manual_seed(5)
    x = torch.rand(128, WIDTHS[0])
    a = PV.outputs(whole, LAW, x)
    assert torch.equal(a, PV.outputs(split, LAW, x))
    assert len(torch.unique(a, dim=0)) > 8, "the vehicle's outputs must vary with the input"


def _freezer(program, *, max_neurons: int) -> ProgramFreezer:
    """The bundle freezer of the stock fabric's point (the export step's, ``OdinHaccDeploymentStep``)."""
    contract = SpikingDeploymentContract.from_pipeline_config({
        "device": "cpu", "simulation_steps": PV.T, "spiking_family": "lif", "spiking_variant": "streamed",
        "spiking_mode": "lif", "firing_mode": "Novena", "thresholding_mode": "<=", "spike_generation_mode": "Uniform",
        "firing_granularity": "per_event", "membrane_bits": 8, "membrane_arithmetic": "saturating_unsigned",
        "weight_sign_granularity": "per_axon", "weight_bits": STOCK_FABRIC.weight_bits})
    params = resolve_platform_mapping_params(list(STOCK_FABRIC.cores), allow_coalescing=False)
    return ProgramFreezer(program, contract=contract, timesteps=PV.T, weight_bits=STOCK_FABRIC.weight_bits,
                          effective_max_axons=params.effective_max_axons, max_neurons=max_neurons, membrane_init=0,
                          weight_sign_granularity="per_axon")


def test_a_program_of_two_neural_segments_is_refused_at_freeze():
    """The bundle freezes one neural segment's cores; the chain built with one segment per hop has two."""
    fabric = dict(STOCK_FABRIC.cores[0], count=8)
    params = resolve_platform_mapping_params([fabric], allow_coalescing=False)
    ir = PV.integer_ir(PV.chain(WIDTHS), max_axons=params.effective_max_axons, max_neurons=256,
                       bits=STOCK_FABRIC.weight_bits)
    one = build_hybrid_hard_core_mapping(ir_graph=ir, cores_config=[fabric])
    two = build_hybrid_hard_core_mapping(ir_graph=ir, cores_config=[fabric], per_hop_neural_segments=True)
    assert sum(s.kind == "neural" for s in one.stages) == 1 and sum(s.kind == "neural" for s in two.stages) == 2
    _freezer(one, max_neurons=256)
    with pytest.raises(OdinHaccExportRefusal, match="carries 2 neural segment"):
        _freezer(two, max_neurons=256)


def test_the_bundle_freezer_runs_a_split_hidden_layer_on_the_stock_fabric():
    """The FPGA back end's own declaration of the core (``STOCK_FABRIC``: logical slots, each a row pair the exporter
    places): the hidden layer split by the packer over cores of 32 neurons is frozen sample by sample, and the ODIN
    cycle-accurate twin reproduces the HCM reference record exactly, as the export step gates it."""
    fabric = dict(STOCK_FABRIC.cores[0], count=8, max_neurons=32)
    params = resolve_platform_mapping_params([fabric], allow_coalescing=False)
    ir = PV.integer_ir(PV.chain(WIDTHS), max_axons=params.effective_max_axons, max_neurons=256,
                       bits=STOCK_FABRIC.weight_bits)
    program = PV.pack(ir, (fabric,), splitting=True)
    assert any(r.get("split_group_id") is not None for _, _, r in PV.placements(program))
    assert odin_check(program, ir, (fabric,)).established("theorem1")
    freezer = _freezer(program, max_neurons=32)
    flow = PV.flow(program, LAW)
    assert readout_core_of(program, _segment(program), classes=WIDTHS[-1]) >= 0
    torch.manual_seed(7)
    for index, sample in enumerate(torch.rand(4, 1, WIDTHS[0])):
        with torch.no_grad():
            _, reference = flow.forward_with_recording(sample, sample_index=index)
        frozen = freezer.freeze(sample.numpy(), sample_index=index, label=0)
        assert_spike_parity_or_raise(reference, frozen.record)
        assert certify_run_records(reference, frozen.record, backend=BACKEND_NAME).passed


def test_a_readout_split_across_odin_cores_is_refused_at_freeze(odin_programs):
    """The bundle's readout rule reads one core's neurons in order; a readout spread over cores has no such core,
    though the static check establishes the program (the refusal is the bundle's, not exactness's)."""
    ir, _, _, readout_split = odin_programs
    segment = _segment(readout_split)
    readout = max(r["ir_node_id"] for _, _, r in PV.placements(readout_split))
    assert sum(1 for _, _, r in PV.placements(readout_split) if r["ir_node_id"] == readout) > 1
    assert odin_check(readout_split, ir, odin_cores(max_neurons=4, count=40)).established("theorem1")
    with pytest.raises(OdinHaccExportRefusal, match="reads ONE core's neurons in order"):
        readout_core_of(readout_split, segment, classes=WIDTHS[-1])


def test_two_weight_blocks_on_one_odin_core_are_refused_and_flagged():
    """Two output tiles of one layer (the IR tiled at 32 neurons, one latency) packed by the toolchain onto one of
    two ODIN cores: two weight blocks share a per-event core, which the guard refuses and the check flags."""
    params = resolve_platform_mapping_params(list(odin_cores()), allow_coalescing=False)
    ir = PV.integer_ir(PV.chain((8, 40, 60, 6)), max_axons=params.effective_max_axons, max_neurons=32,
                       bits=ODIN["weight_bits"])
    program = PV.pack(ir, odin_cores(count=2), splitting=False)
    assert max(len(records) for records in _segment(program).soft_core_placements_per_hard_core) == 2
    with pytest.raises(MappingTransformRefusalError, match="core coalescing is refused"):
        PV.flow(program, LAW)
    h7 = odin_check(program, ir, odin_cores(count=2)).results["H7"]
    assert h7.status == FAILED and {v.rule for v in h7.violations} == {"co_residency"}


def test_a_wide_fan_in_is_refused_by_name_under_odins_declaration():
    """A neuron with 200 inputs on cores of 127 logical inputs: the mapper refuses it, naming the declaration."""
    with pytest.raises(WideFanInUnsupportedError, match="allow_coalescing=False"):
        odin_ir(PV.chain((8, 200, 6)))


@pytest.mark.parametrize("field", ["psum_role", "coalescing_group_id"])
def test_an_odin_program_carrying_a_fan_in_fragment_is_refused_and_flagged(odin_programs, field):
    ir, whole, _, _ = odin_programs
    PV.flow(whole, LAW)   # the clean program passes the guard
    bad = copy.deepcopy(whole)
    _, _, record = next(iter(PV.placements(bad)))
    record[field] = 1
    with pytest.raises(MappingTransformRefusalError, match="fan-in splitting"):
        PV.flow(bad, LAW)
    h7 = odin_check(bad, ir, odin_cores()).results["H7"]
    assert h7.status == FAILED and {v.rule for v in h7.violations} == {"fan_in_fragment"}


def test_a_wide_fan_in_built_with_coalescing_on_odin_cores_is_refused_and_flagged():
    """ODIN's cores with coalescing declared against the bundle: the mapper builds the 200-input neuron as a
    coalescing group, which the per-event guard refuses and the check flags by its role."""
    ir = odin_ir(PV.chain((8, 200, 6)), allow_coalescing=True)
    program = PV.pack(ir, odin_cores(), splitting=False, coalescing=True)
    assert any(r.get("coalescing_group_id") is not None for _, _, r in PV.placements(program))
    with pytest.raises(MappingTransformRefusalError):
        PV.flow(program, LAW)
    h7 = odin_check(program, ir, odin_cores()).results["H7"]
    assert h7.status == FAILED and "fan_in_fragment" in {v.rule for v in h7.violations}
