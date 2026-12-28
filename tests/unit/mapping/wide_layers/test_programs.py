"""A kernel that needs more cores than the chip runs in parts, in different passes: refused undeclared, and declared the
program's outputs equal those of the single-pass plan of a chip that holds one copy per position, at atol 0, for a copy
per position and for shared kernels in every form of the planner. Both planes plan one program, and the static check
establishes the theorem's conditions, the parts compared neuron by neuron with the network mapped without core limits.
A changed cell of one part changes the outputs, and a part with a readout range of its own fails the check."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
import torch

from mimarsinan.certification.program_check import CheckDeclaration
from mimarsinan.certification.program_check.check import check_deployment
from mimarsinan.certification.program_check.report import T1
from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.mapping.packing.infeasibility_proofs import CoreCapacityRefusal
from mimarsinan.mapping.support.wide_layers import WideLayerSplit
from mimarsinan.mapping.weight_programming import weight_programming_report

from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs
from unit.mapping.lanes.lane_planes import builder_plane, candidate_plane
from unit.mapping.position_multiplexing import vehicles as W02

from . import vehicles as V

LANES = ("L", "E")
#: The planner's forms: a copy per position, one shared copy, shared passes, layer copies and a batch pipeline.
PLANS = {
    "copy_per_position": {},
    "shared_kernels": {"position_multiplexing": True},
    "shared_passes": {"position_multiplexing": True, "pipelined_multiplexing": True},
    "layer_copies": {"position_multiplexing": True, "pipelined_multiplexing": True, "layer_replication": True},
    "batch_of_two": {"position_multiplexing": True, "pipelined_multiplexing": True, "batch_pipeline_slots": 2,
                     "carry_input_slots": 2},
}


def _chip(plan="copy_per_position", split=True, classes=LANES, **geometry):
    return V.platform(classes, split=split, **{**V.SMALL, **geometry}, **PLANS[plan])


@pytest.fixture(scope="module")
def reference():
    """The outputs of the undeclared mapping on a chip that holds everything: one pass per segment."""
    chip = {**V.platform(LANES, count=4096, axons=V.SMALL["axons"], neurons=V.SMALL["neurons"]), "allow_scheduling": False}
    prog = V.program(chip)
    x = integer_inputs(prog, 8)
    hybrid = V.build(chip)
    assert not any(s.schedule_pass_index for s in V.neural(hybrid))
    return x, V.value(hybrid, x)


@pytest.mark.parametrize("plan", ["copy_per_position", "shared_kernels", "shared_passes"])
def test_undeclared_the_chip_refuses_the_network_by_name(plan):
    with pytest.raises(Exception) as refused:
        V.build(_chip(plan, split=None))
    assert isinstance(refused.value, CoreCapacityRefusal) or "does not pack" in str(refused.value)


def test_only_the_kernels_no_pass_holds_are_cut():
    """The two convolutions of 144 rows x 16 outputs need 8 cores with a fused add's operand rows."""
    whole, cut = (V.part_columns(V.program(_chip(split=split)).ir) for split in (None, True))
    assert all(len(parts) == 1 for parts in list(whole.values())[:-1])
    changed = {layer for layer in whole if whole[layer] != cut[layer]}
    assert changed and all(cut[layer] == {(0, 8), (8, 16)} for layer in changed)


@pytest.mark.parametrize("plan", sorted(PLANS))
def test_the_cut_program_equals_the_single_pass_plan(reference, plan):
    x, want = reference
    chip = _chip(plan)
    hybrid = V.build(chip)
    assert max(len(s.hard_core_mapping.cores) for s in V.neural(hybrid)) <= V.SMALL["count"]
    if "batch_pipeline_slots" in PLANS[plan]:
        got = torch.cat([V.value(hybrid, x[i:i + 2]) for i in range(0, len(x), 2)])
        assert_exact(got, want)
        return
    assert_exact(V.value(hybrid, x), want)
    codes, steps = run_golden(hybrid, x)
    assert_exact(torch.as_tensor(codes * steps), want)


def test_with_shared_kernels_each_part_loads_once():
    report = weight_programming_report(V.build(_chip("shared_kernels")))
    assert report.params_programmed == report.params_unique


@pytest.mark.parametrize("plan", ["copy_per_position", "shared_kernels", "shared_passes"])
def test_both_planes_plan_one_program(plan):
    chip = _chip(plan)
    candidate, builder = candidate_plane(V.program(chip), chip, V.CLASSES), builder_plane(V.program(chip), chip)
    for key in ("segments", "host_ops", "specs", "passes", "tiles", "cells", "written", "carry"):
        assert candidate[key] == builder[key], key


def _check(prog, chip, program=None):
    unbounded = {**chip, "cores": [{**chip["cores"][0], "max_axons": 1 << 20, "max_neurons": 1 << 20, "count": 1}],
                 V.KEY: None}
    decl = CheckDeclaration(core_types=tuple(dict(c) for c in chip["cores"]), semantics="value_integer", window=1,
                            pass_transfer="collapse")
    return check_deployment(V.build(chip, prog) if program is None else program, ir_graph=prog.ir, declaration=decl,
                            identity=build_identity_hybrid_mapping(ir_graph=prog.ir),
                            unbounded_ir=V.program(unbounded).ir)


@pytest.mark.parametrize("plan", ["copy_per_position", "shared_kernels", "shared_passes"])
def test_the_static_check_establishes_the_theorem_on_the_cut_program(plan):
    chip = _chip(plan)
    report = _check(V.program(chip), chip)
    assert report.established(T1), report.summary()


def _part(ir):
    """One core of the second part of a cut layer."""
    return next(c for c in ir.get_neural_cores() if tuple(c.perceptron_output_slice or ()) == (8, 16)
                and c.weight_bank_id is not None)


def test_a_part_with_a_readout_range_of_its_own_fails_the_check():
    """The fault a cut in the network's source makes: each part calibrated to a range of its own."""
    chip = _chip()
    prog = copy.deepcopy(V.program(chip))
    core = _part(prog.ir)
    law = dataclasses.replace(core.readout_law, m0=np.asarray(core.readout_law.m0) + 1)
    for c in prog.ir.get_neural_cores():
        if c.weight_bank_id == core.weight_bank_id:
            c.readout_law = law
    failures = _check(prog, chip).failures_by_condition()
    assert "ir-tiling" in failures, failures


def test_a_fused_operand_read_from_another_neuron_fails_the_check():
    """An operand row holds no weight, so only the law's operand shows that it reads the wrong residual value."""
    chip = _chip()
    prog = copy.deepcopy(V.program(chip))
    core = next(c for c in prog.ir.get_neural_cores() if (np.asarray(getattr(c.readout_law, "operand_row", [-1])) >= 0).any())
    a, b = (int(r) for r in np.asarray(core.readout_law.operand_row)[:2])
    core.input_sources[[a, b]] = core.input_sources[[b, a]]
    failures = _check(prog, chip).failures_by_condition()
    assert "ir-tiling" in failures, failures


@pytest.mark.parametrize("plan", ["copy_per_position", "shared_kernels"])
def test_a_changed_cell_of_one_part_changes_the_outputs(reference, plan):
    x, want = reference
    chip = _chip(plan)
    prog = copy.deepcopy(V.program(chip))
    bank = prog.ir.weight_banks[_part(prog.ir).weight_bank_id]
    bank.core_matrix = np.array(bank.core_matrix)
    bank.core_matrix[: bank.core_matrix.shape[0] // 2] += 3
    assert not torch.equal(V.value(V.build(chip, prog), x).reshape(want.shape), want)


def test_the_residency_planner_runs_the_cut_program(reference):
    x, want = reference
    for step in ("floor", "stateless"):
        chip = {**_chip(), "residency_plan": {"step": step}}
        assert_exact(V.value(V.build(chip), x), want)


class TestStreamedLif:
    """Per-cycle cores: a convolution of 20 outputs on a chip of one core of 16 neurons."""

    CORES = [{"max_axons": 64, "max_neurons": 16, "count": 1, "has_bias": True}]

    @pytest.mark.parametrize("shared", [False, True])
    def test_outputs_and_counts_equal_the_uncut_program(self, shared):
        rep = W02.lif_conv_chain(widths=(6, 20))
        declared = {"cores": self.CORES, "allow_scheduling": True, "allow_neuron_splitting": True, V.KEY: True}
        whole = W02.lif_ir(rep, 64, 16)
        cut = W02.lif_ir(rep, 64, 16, wide_layers=WideLayerSplit.of(declared))
        assert len(cut.get_neural_cores()) == len(whole.get_neural_cores()) + 25
        with pytest.raises(Exception, match="does not pack|cores"):
            W02.build(whole, self.CORES, shared, allow_neuron_splitting=True)
        hybrid = W02.build(cut, self.CORES, shared, allow_neuron_splitting=True)
        identity = W02.lif_flow(build_identity_hybrid_mapping(ir_graph=whole))
        for seed in range(3):
            x = torch.rand(4, *W02.LIF_SHAPE, generator=torch.Generator().manual_seed(seed))
            with torch.no_grad():
                want = identity(x)
                assert torch.equal(W02.lif_flow(hybrid)(x), want)
            assert 0 < float(want.mean()) < W02.T
