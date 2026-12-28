"""H7 on per-event cores reads a neuron split off the program record: an output tile passes, a fan-in fragment fails.

The supplement's Lemma 2 makes a neuron split cost-only (each part reads the same inputs, its axon sources replicated,
and the same stored values), and H7 rejects a split fan-in of a per-event neuron. The static check therefore passes a
placement of a split layer exactly when the record shows an output tile: per column the identity neuron's own events
in its slot order (``event_order``), every identity column placed once (``tiles`` coverage), the identity core's stored
values (``H1-theta``), no partial-sum role and no coalescing group (``fan_in_fragment``). Each mutant below breaks one
of these and is named; the clean split program establishes Theorem 1 and runs the unsplit program's outputs."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from mimarsinan.certification.program_check.report import ESTABLISHED, VACUOUS
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.models.spiking.serial import MappingTransformRefusalError

from unit.certification.program_check import per_event_vehicles as PV
from unit.certification.program_check.test_mutants import _failed
from unit.models.spiking.serial.test_serial_executors import PER_EVENT_LAW

WHOLE, SPLIT = PV.cores(32), PV.cores(4)


@pytest.fixture(scope="module")
def built():
    ir = PV.integer_ir(PV.chain())
    return ir, PV.pack(ir, WHOLE, splitting=False), PV.pack(ir, SPLIT, splitting=True)


def _fragment(program, index: int = 0):
    """The ``index``-th placement that carries a split group, with its hard core."""
    found = [(stage, h, record) for stage, h, record in PV.placements(program)
             if record.get("split_group_id") is not None]
    stage, h, record = found[index]
    return stage.hard_core_mapping.cores[h], record


def _owned(core) -> np.ndarray:
    """The core's grid as an owned dense matrix (it takes precedence over the placements), for editing."""
    core.core_matrix = np.array(core.get_core_matrix(), dtype=np.float64, copy=True)
    return core.core_matrix


def _event_rows(core, record) -> np.ndarray:
    """The rows that carry an event of the placement's columns (a named source and a nonzero weight)."""
    lo = int(record["neuron_offset"])
    block = np.asarray(core.get_core_matrix())[:, lo:lo + int(record["neurons"])]
    named = np.array([not s.is_off_ for s in core.axon_sources[:block.shape[0]]], dtype=bool)
    return np.flatnonzero(named & (block != 0).any(axis=1))


def _x(rows: int = 256) -> torch.Tensor:
    torch.manual_seed(5)
    return torch.rand(rows, PV.WIDTHS[0])


def test_the_split_program_spreads_each_on_chip_layer_over_cores(built):
    _, whole, split = built
    groups = {r["ir_node_id"] for _, _, r in PV.placements(split) if r.get("split_group_id") is not None}
    assert len(groups) == 2, groups   # the hidden layer and the readout are both split
    assert sum(1 for _ in PV.placements(split)) == 5 and sum(1 for _ in PV.placements(whole)) == 2


def test_an_output_tile_passes_the_static_check(built):
    ir, _, split = built
    report = PV.check(split, ir, SPLIT)
    h7 = report.results["H7"]
    assert h7.status == ESTABLISHED and h7.checked == 5, [v.text() for v in h7.violations]
    assert report.established("theorem1"), report.theorem1


def test_the_split_mapping_runs_the_unsplit_mappings_outputs(built):
    """The per-event guard passes the output tiles, and every output count equals the unsplit program's."""
    ir, whole, split = built
    x = _x()
    a, b = PV.outputs(whole, PER_EVENT_LAW, x), PV.outputs(split, PER_EVENT_LAW, x)
    assert torch.equal(a, b)
    assert len(torch.unique(a, dim=0)) > 8, "the vehicle's outputs must vary with the input"
    assert PV.check(whole, ir, WHOLE).established("theorem1")


def test_the_check_reads_the_record_not_the_label(built):
    """An output tile without its label still passes, and a whole placement labelled split still passes."""
    ir, whole, split = built
    unlabelled = copy.deepcopy(split)
    for _, _, record in PV.placements(unlabelled):
        record.pop("split_group_id", None)
    assert PV.check(unlabelled, ir, SPLIT).results["H7"].status == ESTABLISHED
    labelled = copy.deepcopy(whole)
    for _, _, record in PV.placements(labelled):
        record["split_group_id"] = 7
    assert PV.check(labelled, ir, WHOLE).results["H7"].status == ESTABLISHED


def test_an_axon_dropped_from_one_fragment(built):
    ir, _, split = built
    bad = copy.deepcopy(split)
    core, record = _fragment(bad)
    row = int(_event_rows(core, record)[0])
    core.axon_sources[row] = SpikeSource(-1, 0, is_input=False, is_off=True)
    core._axon_source_spans = None
    report = PV.check(bad, ir, SPLIT)
    _failed(report, "H7", "event_order")
    _failed(report, "tiles", "fan_in")


def test_a_fragment_folding_its_events_in_another_order(built):
    """Two event rows of a fragment swapped, sources and weights: every fan-in summed per source is unchanged, so the
    tiles hold, and only the per-event fold's slot order differs."""
    ir, _, split = built
    bad = copy.deepcopy(split)
    core, record = _fragment(bad)
    a, b = (int(r) for r in _event_rows(core, record)[:2])
    grid = _owned(core)
    grid[[a, b]] = grid[[b, a]]
    core.axon_sources[a], core.axon_sources[b] = core.axon_sources[b], core.axon_sources[a]
    core._axon_source_spans = None
    report = PV.check(bad, ir, SPLIT)
    assert report.results["tiles"].status == ESTABLISHED, [v.text() for v in report.results["tiles"].violations]
    _failed(report, "H7", "event_order")


def test_overlapping_neuron_slices(built):
    ir, _, split = built
    bad = copy.deepcopy(split)
    _, record = _fragment(bad, 1)
    lo, hi = record["neuron_range_in_original"]
    record["neuron_range_in_original"] = [lo - 1, hi - 1]   # one column shared with its sibling, one left out
    report = PV.check(bad, ir, SPLIT)
    _failed(report, "tiles", "coverage")
    _failed(report, "H7", "event_order")


def test_a_threshold_changed_in_one_fragment(built):
    ir, _, split = built
    bad = copy.deepcopy(split)
    core, _ = _fragment(bad)
    core.threshold = float(np.max(core.threshold)) + 1.0
    _failed(PV.check(bad, ir, SPLIT), "H1-theta", "threshold")


@pytest.mark.parametrize("field", ["psum_role", "coalescing_group_id"])
def test_a_fan_in_role_on_a_fragment(built, field):
    """A role of a fan-in fragment is named by the check and refused by the per-event guard."""
    ir, _, split = built
    bad = copy.deepcopy(split)
    _, record = _fragment(bad)
    record[field] = 1
    report = PV.check(bad, ir, SPLIT)
    _failed(report, "H7", "fan_in_fragment")
    assert report.results["H7"].violation_count == 1
    with pytest.raises(MappingTransformRefusalError, match="fan-in splitting"):
        PV.flow(bad, PER_EVENT_LAW)


def test_the_split_program_under_per_cycle_firing_leaves_h7_vacuous(built):
    ir, _, split = built
    report = PV.check(split, ir, SPLIT, firing_granularity="per_cycle")
    assert report.results["H7"].status == VACUOUS and report.established("theorem1")
