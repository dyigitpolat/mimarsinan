"""The shape-only scaling ladder harness: law columns against hand computations.

The point: a two-layer conv network (3x3 conv 1->10, 1x1 conv 10->10, GAP, Linear
10->4) under the value-domain contract on 15-axon x 16-neuron cores without an
on-core bias, so the bias rides one axon and every softcore fills a core alone
(two never fit side by side). Each conv output position is one bank-backed
softcore: 10 x 10 cells (9 taps + bias) and 11 x 10 (10 channels + bias); the head
is 11 x 4. The value-domain contract computes every ReLU and the GAP on the host,
so the host ops split three neural segments (conv1 | conv2 | head), each at one
latency level. A test-only physics declares eight constants, so every Pi has a
closed hand form; the regime thresholds are this test's reading constants.

Two more networks witness one law each: a single 3x3 conv 1->6 (one neural segment
under the value-domain contract; its encoding conv on the host under the spiking
contract, so no on-chip softcore), and a conv pair whose second 3x3 patch is 37
axons wide (fused cores on 16-axon cores when coalescing is undeclared).
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import math
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import mimarsinan.deployment_record.introspection.scaling_ladder as ladder
import mimarsinan.deployment_record.introspection.scaling_ladder_law as law
import mimarsinan.deployment_record.introspection.scaling_ladder_types as ladder_types
from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.deployment_record.platform_physics import profile_from_dict
from mimarsinan.deployment_record.schema.provenance import Band
from mimarsinan.mapping.layout.layout_packer import pack_layout
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING, SPIKING_PACKAGING
from mimarsinan.mapping.support.schedule.pass_cut import transfer_for
from mimarsinan.mapping.verification.onchip_fraction import estimate_onchip_fractions
from mimarsinan.search.problems.joint.candidate_fragments import (
    StageSemantics,
    candidate_program_facts,
    with_stage_placements,
)
from mimarsinan.torch_mapping.converter import convert_torch_model

MODULES = [Path(ladder.__file__), Path(law.__file__), Path(ladder_types.__file__)]
READING = law.RegimeReading(capacity_free_max=0.099, resident_dominant_min=62.9, source="test reading")
T, ACTIVITY, BITS = 4, 0.5, 4
CONSTANTS = {  # display units: pJ and ns
    "e_mac": 1.0, "t_cycle": 10.0, "e_dma_per_byte": 2.0, "e_program_per_byte": 3.0,
    "e_core_program": 5.0, "t_program_per_byte": 7.0, "e_core_init": 11.0, "t_core_init": 13.0,
}
PHYSICS = profile_from_dict({
    "format_version": 1, "name": "ladder_test", "display_name": "Ladder test", "description_file": "t.md",
    "validity": {"measurement_kind": "projection"},
    "constants": {k: {"nominal": v, "evidence_kind": "estimated", "note": "test"} for k, v in CONSTANTS.items()},
})
CONV1, CONV2, HEAD = 10 * 10, 11 * 10, 11 * 4
SEGMENTS = 3  # conv1 | ReLU (host) | conv2 | ReLU, GAP (host) | head
F_HAND = 2 * 4 * 4 + 1  # packed tiles at side 4: one core per softcore


class _TwoConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.b1, self.r1 = nn.Conv2d(1, 10, 3, padding=1, bias=False), nn.BatchNorm2d(10), nn.ReLU()
        self.c2, self.b2, self.r2 = nn.Conv2d(10, 10, 1, bias=False), nn.BatchNorm2d(10), nn.ReLU()
        self.pool, self.flatten, self.fc = nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(10, 4)

    def forward(self, x):
        x = self.r2(self.b2(self.c2(self.r1(self.b1(self.c1(x))))))
        return self.fc(self.flatten(self.pool(x)))


class _OneConv(nn.Module):
    """One 3x3 conv 1->6 with its bias: every output position a 10 x 6 softcore on one shared bank."""

    def __init__(self):
        super().__init__()
        self.c, self.r = nn.Conv2d(1, 6, 3, padding=1), nn.ReLU()

    def forward(self, x):
        return self.r(self.c(x))


class _WidePatch(nn.Module):
    """conv1 1->4 3x3 (10-axon patches), conv2 4->4 3x3 (37-axon patches), GAP, Linear 4->2 (5 x 2)."""

    def __init__(self):
        super().__init__()
        self.c1, self.b1, self.r1 = nn.Conv2d(1, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4), nn.ReLU()
        self.c2, self.b2, self.r2 = nn.Conv2d(4, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4), nn.ReLU()
        self.pool, self.flatten, self.fc = nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2)

    def forward(self, x):
        x = self.r2(self.b2(self.c2(self.r1(self.b1(self.c1(x))))))
        return self.fc(self.flatten(self.pool(x)))


def _network(side: int, model: type = _TwoConv, name: str = "two_conv",
             packaging=MVM_PACKAGING) -> ladder.LadderNetwork:
    torch.manual_seed(0)
    shape = (1, side, side)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flow = convert_torch_model(model().eval(), shape, 4, packaging=packaging, strict=False).eval()
        params, macs, ops = estimate_onchip_fractions(flow, shape, 4, metrics=("params", "macs", "ops"))
    return ladder.LadderNetwork(
        name=name, mapper_repr=flow.get_mapper_repr(), resolution=shape,
        total_params=float(sum(p.numel() for p in flow.parameters())),
        host_census={"host_macs": macs.host, "onchip_macs": macs.onchip, "compute_op_count": ops.host,
                     "host_params": params.host, "onchip_params": params.onchip},
        conversion=ladder.certificate_record(getattr(flow, "conversion_certificate", None)),
    )


def _platform(cores: int) -> dict:
    return {
        "cores": [{"max_axons": 15, "max_neurons": 16, "count": cores, "has_bias": False}],
        "allow_scheduling": True, "max_schedule_passes": 64, "allow_neuron_splitting": False,
        "allow_coalescing": True, "weight_bits": BITS, "simulation_steps": T, "activity_factor": ACTIVITY,
        "platform_physics_resolved": PHYSICS.to_dict(),
    }


def _facts(softcores, noc, platform):
    semantics = StageSemantics()
    noc = with_stage_placements(softcores, noc, semantics)
    return noc, candidate_program_facts(softcores, noc, semantics, timesteps=platform["simulation_steps"],
                                        weight_bits=platform["weight_bits"],
                                        pass_transfer=transfer_for(streamed=False))


def _row(side: int = 4, cores: int = 64, k: int = 16, platform: dict | None = None, **declared):
    network = _network(side)
    platform = _platform(cores) if platform is None else platform
    census = ladder.shape_census(network, platform)
    priced = ladder.price_program(network, census, platform, _facts)
    return ladder.ladder_row(network, census, priced, {**platform, "inference_batch_K": k, **declared}, READING)


def _positions(side: int) -> int:
    return side * side


class TestHandComputation:
    def test_cells_tiles_and_x_on_one_point(self):
        row = _row(side=4, cores=64)
        logical = CONV1 + CONV2 + HEAD
        as_mapped = _positions(4) * (CONV1 + CONV2) + HEAD
        tiles = 2 * _positions(4) + 1
        assert (row["logical_cells"], row["as_mapped_cells"], row["packed_tiles"]) == (logical, as_mapped, tiles)
        assert row["x_fluid"] == pytest.approx(logical / (64 * 15 * 16), rel=1e-12)
        assert row["x_packed"] == pytest.approx(tiles / 64, rel=1e-12)
        assert row["replication"] == pytest.approx(as_mapped / logical, rel=1e-12)

    def test_pi_and_pi_over_k_on_one_point(self):
        row = _row(side=4, cores=64, k=16)
        tiles = 2 * _positions(4) + 1
        cells = _positions(4) * (CONV1 + CONV2) + HEAD
        # Every segment fits the 64 cores, so the program runs one pass per segment; each pass is one
        # execution stage at one latency level, which runs T + 0 + 1 steps under the default LIF window
        # (chip_simulation/stage_timesteps.py, the executed-window rule).
        steps = SEGMENTS * (T + 1)
        assert (row["passes"], row["latency_steps"]) == (SEGMENTS, steps)
        once_bytes = _positions(4) * (math.ceil(CONV1 * BITS / 8) + math.ceil(CONV2 * BITS / 8)) \
            + math.ceil(HEAD * BITS / 8)
        assert row["programmed_bytes_once"] == once_bytes and row["programmed_cores_once"] == tiles
        c = CONSTANTS
        # [consts fix round, R1] Pi's numerator is the write law's tile writes (fetch and commit per byte), the one
        # pricer of every per-inference write; [consts] the law charges e_core_program once per written core.
        pi_e = ((c["e_dma_per_byte"] + c["e_program_per_byte"]) * once_bytes + c["e_core_program"] * tiles) / (
            c["e_mac"] * cells * T * ACTIVITY + c["e_core_init"] * tiles)
        pi_t = c["t_program_per_byte"] * once_bytes / (c["t_cycle"] * steps + c["t_core_init"] * tiles)
        for axis, expected in (("energy", pi_e), ("time", pi_t)):
            assert row[axis]["pi"] == pytest.approx([expected] * 3, rel=1e-12)
            assert row[axis]["pi_over_k"] == pytest.approx([expected / 16] * 3, rel=1e-12)
            print(f"[ladder] hand point: Pi_{axis} = {expected:.6g}, Pi/K = {expected / 16:.6g}")


def _snapshots(census, axons: int, neurons: int, bound: int, *, splitting: bool, coalescing: bool):
    pack = pack_layout(softcores=census.softcores, core_types=[LayoutHardCoreType(axons, neurons, bound)],
                       allow_neuron_splitting=splitting, allow_coalescing=coalescing)
    assert pack.feasible
    return tuple(pack.used_core_snapshots or ())


class TestPackedTiles:
    @pytest.mark.parametrize("axons, neurons, splitting", [(8, 16, False), (8, 8, True)])
    def test_a_fused_softcore_counts_its_member_cores(self, axons, neurons, splitting):
        """[W04] With coalescing declared, the packer fuses two 8-axon cores for every softcore wider than one core
        (10 or 11 axons) and keeps it whole, as the hard-core packer does; with 8 neurons and neuron splitting each
        10-neuron softcore takes two windows, each on its own fused core. The packed tile count counts the members."""
        network = _network(4)
        platform = {**_platform(64), "allow_neuron_splitting": splitting,
                    "cores": [{"max_axons": axons, "max_neurons": neurons, "count": 64, "has_bias": False}]}
        assert platform["allow_coalescing"] is True
        census = ladder.shape_census(network, platform)
        shapes = [(10, 10)] * _positions(4) + [(11, 10)] * _positions(4) + [(11, 4)]
        assert sorted((int(s.input_count), int(s.output_count)) for s in census.softcores) == sorted(shapes)
        hand = sum(math.ceil(a / axons) * math.ceil(n / neurons) for a, n in shapes)
        snapshots = _snapshots(census, axons, neurons, hand, splitting=splitting, coalescing=True)
        assert all(int(s.axons_per_core) == 2 * axons for s in snapshots)
        assert sum(int(s.axons_per_core) // axons for s in snapshots) == hand
        print(f"[ladder] fused point {axons}x{neurons}: packed tiles {hand} by hand, {len(snapshots)} fused cores")
        assert ladder.packed_tiles(census, platform) == hand

    def test_without_coalescing_a_wide_softcore_is_refused_by_name(self):
        """[W04] With coalescing undeclared nothing fuses cores (on either packer), so the 37-axon conv2 patch (4
        channels x 9 taps + bias) on 16-axon cores packs nowhere: the footprint is refused by name, with the
        packer's refusal; declared, the patch packs fused on three cores and the tiles are the hand sum, 65."""
        network = _network(4, _WidePatch, "wide_patch")
        platform = {**_platform(64), "allow_coalescing": False, "allow_neuron_splitting": False,
                    "cores": [{"max_axons": 16, "max_neurons": 16, "count": 64, "has_bias": False}]}
        census = ladder.shape_census(network, platform)
        shapes = [(10, 4)] * _positions(4) + [(37, 4)] * _positions(4) + [(5, 2)]
        assert sorted((int(s.input_count), int(s.output_count)) for s in census.softcores) == sorted(shapes)
        with pytest.raises(ladder.LadderGeometryError, match="CoreCapacityRefusal"):
            ladder.packed_tiles(census, platform)
        hand = sum(math.ceil(a / 16) * math.ceil(n / 16) for a, n in shapes)
        assert hand == _positions(4) * (1 + 3) + 1 == 65
        assert ladder.packed_tiles(census, {**platform, "allow_coalescing": True}) == hand

    def test_several_core_shapes_count_each_used_core_by_its_own_members(self):
        """A chip of two core shapes packs (no refusal): each used core counts its own physical members, so with
        coalescing declared and 8-axon narrow cores the 10- and 11-axon softcores land fused on narrow cores or
        whole on wide ones, and the count equals the packer's own sum of members over its used cores."""
        network = _network(4)
        narrow = {"max_axons": 8, "max_neurons": 16, "count": 64, "has_bias": False}
        wide = {"max_axons": 32, "max_neurons": 16, "count": 64, "has_bias": False}
        platform = {**_platform(64), "cores": [narrow, wide]}
        census = ladder.shape_census(network, platform)
        bound = sum(math.ceil(int(s.input_count) / 8) * math.ceil(int(s.output_count) / 16) for s in census.softcores)
        pack = pack_layout(softcores=census.softcores,
                           core_types=[LayoutHardCoreType(8, 16, bound), LayoutHardCoreType(32, 16, bound)],
                           allow_neuron_splitting=platform["allow_neuron_splitting"], allow_coalescing=True)
        assert pack.feasible
        tiles = ladder.packed_tiles(census, platform)
        assert tiles == sum(int(s.tiles) for s in pack.used_core_snapshots)
        assert len(pack.used_core_snapshots) <= tiles


class TestReplicationAndResolution:
    def test_replication_equals_a_hand_count_on_a_two_layer_conv_point(self):
        row = _row(side=8, cores=256)
        assert row["replication"] == pytest.approx(
            (_positions(8) * (CONV1 + CONV2) + HEAD) / (CONV1 + CONV2 + HEAD), rel=1e-12)

    def test_x_fluid_is_resolution_free_while_x_packed_and_replication_are_not(self):
        low, high = _row(side=4, cores=16), _row(side=8, cores=16)
        assert low["x_fluid"] == high["x_fluid"]
        assert low["x_packed"] != high["x_packed"]
        assert low["replication"] != high["replication"]


class TestDeterminism:
    def test_two_runs_give_identical_rows_except_wall_and_rss(self):
        volatile = {"layout_wall_s", "point_wall_s", "peak_rss_bytes"}
        first, second = _row(cores=8), _row(cores=8)
        assert {k: v for k, v in first.items() if k not in volatile} == {
            k: v for k, v in second.items() if k not in volatile}


class TestRegimeAndOverhead:
    def test_labels_follow_the_thresholds_and_a_crossing_band_straddles(self):
        crossing = law.regime(Band(0.05, 0.1, 0.2, "b"), READING, multiplexed=True)
        assert crossing == {"low": "capacity-free", "nominal": "informative", "high": "informative",
                            "reading": law.STRADDLES}
        assert law.regime(Band(70.0, 80.0, 90.0, "b"), READING, multiplexed=True)["reading"] == "resident-dominant"
        assert law.regime(Band(0.01, 0.02, 0.03, "b"), READING, multiplexed=False)["reading"] == law.RESIDENT

    def test_row_labels_match_the_printed_thresholds(self):
        row = _row(cores=8, k=1)
        for axis in ("energy", "time"):
            labels = row[axis]["regime"]
            for corner, value in zip(law.CORNERS, row[axis]["pi_over_k"]):
                assert labels[corner] == READING.label(value)
        assert row["regime_reading"]["capacity_free_max"] == READING.capacity_free_max

    def test_multi_pass_point_prints_the_priced_and_closed_form_overheads(self):
        row = _row(cores=8, k=16)
        assert row["passes"] >= 2 and row["x_packed"] > 1
        for axis in ("energy", "time"):
            m = row[axis]["overhead"]
            assert m is not None and min(m["toolchain_priced"]) >= 1.0
            print(f"[ladder] multi-pass point, {axis}: M toolchain {m['toolchain_priced']}, "
                  f"floor {m['closed_form_floor']} ({m['rel_diff_floor']}), "
                  f"stateless {m['closed_form_stateless']} ({m['rel_diff_stateless']})")

    def test_kappa_and_m_are_priced_per_corner_without_re_sorting(self):
        compute = Band(1.0, 2.0, 4.0, "compute")
        boundary = law.sub_corners(Band(2.0, 3.0, 4.5, "no host"), compute, "boundary")
        assert boundary == (1.0, 1.0, 0.5)  # corner-aligned: no re-sorting after the subtraction
        m = law.overhead(compute=compute, boundary=boundary, period_writes=Band(4.0, 4.0, 4.0, "period"),
                         once=Band(8.0, 8.0, 8.0, "once"), k=2, x=2.0, passes=4)
        assert m is not None
        kappa = [1.0 / 1.0, 1.0 / 2.0, 0.5 / 4.0]
        assert m["kappa"] == pytest.approx(kappa, rel=1e-15)
        assert m["toolchain_priced"] == pytest.approx(
            [1.0 + ka + 2.0 / c for ka, c in zip(kappa, (1.0, 2.0, 4.0))], rel=1e-15)
        assert m["closed_form_stateless"] == pytest.approx(
            [1.0 + 4.0 / c + ka for ka, c in zip(kappa, (1.0, 2.0, 4.0))], rel=1e-15)
        phi = 4 * (2.0 - 1.0) / (3 * 2.0)
        assert m["phi_floor"] == pytest.approx(phi, rel=1e-15)
        assert m["closed_form_floor"] == pytest.approx(
            [1.0 + phi * 4.0 / c + ka for ka, c in zip(kappa, (1.0, 2.0, 4.0))], rel=1e-15)


class TestScheduleReading:
    """The regime reading, M and the write census follow the priced program, not capacity.

    Under U1 every segment's first pass is non-resident, so a program of several
    segments rewrites its cores on every inference even when C >= F.
    """

    def test_at_c_equal_f_the_planner_pins_the_program_and_one_core_less_u1_multiplexes_it(self):
        """[W03] At C = F the three segments' passes fit the cores side by side, so the planner pins every core (the
        floor at r = 0) and the program is written once; one core less, U1's three passes each load from the first
        core and rewrite every period (the executed rotation, finding 4, option (a))."""
        at_f, below = _row(cores=F_HAND, k=1), _row(cores=F_HAND - 1, k=1)
        assert at_f["x_packed"] == 1.0 and below["x_packed"] > 1.0
        assert at_f["capacity_reading"] == law.FITS_BY_CAPACITY
        assert below["capacity_reading"] != law.FITS_BY_CAPACITY
        for row in (at_f, below):
            assert (row["passes"], row["reprogram_passes"], row["segments"]) == (SEGMENTS, SEGMENTS, SEGMENTS)
        assert at_f["schedule_reading"] == law.schedule_reading(0, SEGMENTS)
        assert (at_f["k_star"]["max_writes_per_cell_per_inference"], at_f["reprogrammed_bytes_per_period"]) == (0.0, 0)
        assert below["schedule_reading"] == law.schedule_reading(SEGMENTS, SEGMENTS)
        assert below["schedule_reading"].startswith("U1: multiplexed by 3")
        assert below["k_star"]["max_writes_per_cell_per_inference"] == float(SEGMENTS)
        for axis in ("energy", "time"):
            m_f, m_b = at_f[axis]["overhead"], below[axis]["overhead"]
            assert at_f[axis]["regime"]["reading"] == law.RESIDENT
            assert below[axis]["regime"]["reading"] != law.RESIDENT and m_b is not None
            # The pinned program writes nothing per period: M is the compute plus the boundary, the floor form 1 + kappa.
            assert m_f["toolchain_priced"] == pytest.approx([1.0 + ka for ka in m_f["kappa"]], rel=1e-12)
            assert m_f["phi_floor"] == 0.0
            assert m_f["closed_form_floor"] == pytest.approx([1.0 + ka for ka in m_f["kappa"]], rel=1e-15)
            assert all(b > f for b, f in zip(m_b["toolchain_priced"], m_f["toolchain_priced"]))
            print(f"[ladder] C = F - 1 = {F_HAND - 1}, {axis}: M toolchain {m_b['toolchain_priced']}, "
                  f"floor {m_b['closed_form_floor']}, stateless {m_b['closed_form_stateless']}")

    def test_an_unscheduled_program_of_several_segments_is_pinned_whole(self):
        """[W03] One planned pass of three segments runs three execution stages; the pass fits the declared cores,
        so the planner pins all of them and no stage displaces another (before W03 the rotation rewrote them)."""
        network = _network(4)
        platform = {**_platform(64), "allow_scheduling": False}
        census = ladder.shape_census(network, platform)
        priced = ladder.price_program(network, census, platform, _facts)
        row = ladder.ladder_row(network, census, priced, {**platform, "inference_batch_K": 1}, READING)
        assert (row["passes"], row["reprogram_passes"], row["segments"]) == (1, 1, SEGMENTS)
        assert row["schedule_reading"] == law.schedule_reading(0, SEGMENTS)
        assert (row["k_star"]["max_writes_per_cell_per_inference"], row["reprogrammed_bytes_per_period"]) == (0.0, 0)

    def test_a_resident_program_writes_no_cell_per_inference(self):
        """One conv under the value-domain contract is one neural segment: one pass, never displaced."""
        network = _network(4, _OneConv, "one_conv")
        platform = {**_platform(64), "allow_scheduling": False}
        census = ladder.shape_census(network, platform)
        priced = ladder.price_program(network, census, platform, _facts)
        point = {**platform, "inference_batch_K": 1, "inference_rate_hz": 30.0, "min_lifetime_hours": 43_800.0}
        row = ladder.ladder_row(network, census, priced, point, READING)
        assert (row["passes"], row["reprogram_passes"]) == (1, 1)
        assert row["schedule_reading"].startswith("resident")
        assert row["k_star"]["max_writes_per_cell_per_inference"] == 0.0
        for axis in ("energy", "time"):
            assert row[axis]["regime"]["reading"] == law.RESIDENT and row[axis]["overhead"] is None
        declared = ladder.ladder_row(network, census, dataclasses.replace(priced, endurance=1e6), point, READING)
        assert declared["k_star"]["k_star_census"] == 0.0

    def test_a_multi_pass_resident_program_prints_m_without_period_writes(self):
        """One conv is one neural segment: 16 positions on one shared bank, one 10 x 6 softcore each,
        each alone on a 15-axon core, so F = 16. At C = F/4 the program runs 4 passes and only the
        first writes the bank (the other three are residency passes on it): resident, 0 writes per
        inference, yet multi-pass. M is priced with no period writes, M = 1 + kappa per corner, beside
        the floor form at phi = Q(x - 1)/((Q - 1)x) = 1 (x = Q = 4), which equals the stateless form."""
        network = _network(4, _OneConv, "one_conv")
        census = ladder.shape_census(network, _platform(64))
        f = ladder.packed_tiles(census, _platform(64))
        assert (len(census.softcores), census.segments, f) == (_positions(4), 1, _positions(4))
        platform = _platform(f // 4)
        priced = ladder.price_program(network, census, platform, _facts, tiles=f)
        row = ladder.ladder_row(network, census, priced, {**platform, "inference_batch_K": 16}, READING)
        assert (row["x_packed"], row["passes"], row["reprogram_passes"]) == (4.0, 4, 1)
        assert row["schedule_reading"] == law.schedule_reading(0, 1) and row["schedule_reading"].startswith("resident")
        assert row["k_star"]["max_writes_per_cell_per_inference"] == 0.0
        for axis in ("energy", "time"):
            col = row[axis]
            assert col["regime"]["reading"] == law.RESIDENT
            m = col["overhead"]
            assert m is not None, f"{axis}: no M on a multi-pass point"
            kappa = [b / c for b, c in zip(col["terms"]["boundary"], col["terms"]["compute_only"])]
            assert m["kappa"] == pytest.approx(kappa, rel=1e-15)
            assert m["toolchain_priced"] == pytest.approx([1.0 + ka for ka in kappa], rel=1e-15)
            assert m["phi_floor"] == 1.0
            assert m["closed_form_floor"] == pytest.approx(m["closed_form_stateless"], rel=1e-15)
            assert m["rel_diff_floor"] == pytest.approx(m["rel_diff_stateless"], rel=1e-15)
            assert all(d < 0.0 for d in m["rel_diff_floor"])
            print(f"[ladder] single segment at C = F/4, {axis}: M toolchain {m['toolchain_priced']} "
                  f"(1 + kappa), floor at phi 1 {m['closed_form_floor']} ({m['rel_diff_floor']})")


def _census_quantities(cores: int):
    """G3's candidate-plane quantities of the ladder's program at K = 1, built beside the ladder (the one source)."""
    from mimarsinan.deployment_record.objectives.context import candidate_context_from_platform
    from mimarsinan.deployment_record.quantities.from_candidate import from_candidate
    from mimarsinan.mapping.layout.layout_types import core_types_from_declaration
    from mimarsinan.mapping.noc import collect_noc_fragments
    from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities

    network, platform = _network(4), _platform(cores)
    census = ladder.shape_census(network, platform)
    noc = collect_noc_fragments(softcores=census.softcores, core_types=core_types_from_declaration(platform["cores"]),
                                census=census.wire_census,
                                **ChipCapabilities.from_platform_constraints(platform).layout_kwargs())
    noc, facts = _facts(census.softcores, noc, platform)
    context = candidate_context_from_platform({**platform, "inference_batch_K": 1}, passes=facts.passes,
                                              carry=facts.carry, programming=facts.programming,
                                              latency_steps=facts.latency_steps)
    return from_candidate(layout=None, chip_param_capacity=None, total_params=None, host_side_segment_count=None,
                          context=context)


class TestOneWriteSource:
    """Interaction finding 4, option (a): the ladder reads G3's period census quantities (the most-written cell's
    writes per inference at K = 1 and the period rewrite bytes) as its one source, never a rule of its own."""

    @pytest.mark.parametrize("cores, want", [(F_HAND, (0.0, 0)), (F_HAND - 1, (3.0, 1702))])
    def test_the_row_equals_the_census_quantities_at_c_equal_f_and_below(self, cores, want):
        """At C = F the planner pins the fit [W03]; one core less, U1's three passes rewrite every period."""
        row, q = _row(cores=cores, k=16), _census_quantities(cores)
        assert row["k_star"]["max_writes_per_cell_per_inference"] == q.get("max_writes_per_cell_per_inference").value
        assert row["reprogrammed_bytes_per_period"] == q.get("period_rewrite_bytes").value
        assert row["k_star"]["max_writes_source"].startswith("the period census")
        assert (row["k_star"]["max_writes_per_cell_per_inference"], row["reprogrammed_bytes_per_period"]) == want

    def test_a_resident_program_rewrites_no_byte_per_period(self):
        platform = {**_platform(64), "allow_scheduling": False}
        network = _network(4, _OneConv, "one_conv")
        census = ladder.shape_census(network, platform)
        priced = ladder.price_program(network, census, platform, _facts)
        row = ladder.ladder_row(network, census, priced, {**platform, "inference_batch_K": 1}, READING)
        assert (row["reprogrammed_bytes_per_period"], row["k_star"]["max_writes_per_cell_per_inference"]) == (0, 0.0)

    def test_the_law_module_holds_no_write_rule(self):
        assert not hasattr(law, "WRITES_RULE") and not hasattr(law, "writes_per_inference")


class TestTheLadderReadsTheResidencyPlanner:
    """[W03] The exploration's pricer prices the program the builder deploys under a declared ``residency_plan``: the
    planner's composition on the shape-only plane (the layout walk's wire census and program graph), its pins and its
    period census; the floor plans below the widest layer (conv1's 16 tiles) where a layer-granular plan had none."""

    @staticmethod
    def _floor(cores: int):
        from mimarsinan.mapping.layout.layout_types import core_types_from_declaration
        from mimarsinan.mapping.support.schedule.residency_composition import (
            ShapeOnlyResidency, compose_shape_only_program)

        network, platform = _network(4), _platform(cores)
        census = ladder.shape_census(network, platform)
        comp = compose_shape_only_program(
            census.softcores, core_types_from_declaration(platform["cores"]),
            ShapeOnlyResidency({"step": "floor"}, census.wire_census, census.program),
            allow_coalescing=True, allow_splitting=False, max_schedule_passes=64)
        return comp

    @pytest.mark.parametrize("cores", [F_HAND, F_HAND - 1, 8])
    def test_the_row_prices_the_floors_period_census(self, cores):
        from mimarsinan.deployment_record.build.payload_sizes import params_bytes

        comp = self._floor(cores)
        platform = {**_platform(cores), "residency_plan": {"step": "floor"}}
        row = _row(cores=cores, k=16, platform=platform)
        assert "refusal" not in row and row["passes"] == comp.step[2]
        assert row["reprogrammed_bytes_per_period"] == comp.facts.programmed_bytes(lambda c: params_bytes(c, BITS))
        u1 = _row(cores=cores, k=16)["reprogrammed_bytes_per_period"]
        if cores == F_HAND:
            assert row["reprogrammed_bytes_per_period"] == 0 == u1 and comp.step[0] == 0
        else:
            assert row["reprogrammed_bytes_per_period"] > 0 and u1 > 0
        # The floor programs one copy of a bank-backed conv per output position (its tile groups); U1's bank-clustered
        # passes reuse one copy, so at C = 8 U1 writes fewer bytes (one weight copy across positions is W02's item).
        print(f"[W03 ladder] C = {cores}: floor r* {comp.step[0]}, Q {comp.step[2]}, "
              f"{row['reprogrammed_bytes_per_period']} B per period; U1 {u1} B")


class TestKStar:
    def test_the_two_factors_multiply_to_the_printed_ratio(self):
        row = _row(cores=1)  # 254 logical cells on one 240-cell core: x_fluid > 1
        ks = row["k_star"]
        assert row["x_fluid"] > 1 and row["x_packed"] > 1 and ks["ratio"] > 0
        assert abs(ks["factor_packing_replication"] * ks["factor_rotation"] - ks["ratio"]) <= 1e-12 * ks["ratio"]

    def test_k_star_needs_rate_lifetime_and_endurance(self):
        ks = _row(cores=8, inference_rate_hz=30.0, min_lifetime_hours=43_800.0)["k_star"]
        assert ks["k_star_absent"] == "undeclared: endurance_cycles"
        full = law.k_star(x_fluid=2.0, x_packed=3.0, max_writes=4.0, max_writes_source="hand",
                          rate_hz=30.0, lifetime_hours=10.0, endurance=1e6)
        assert full["k_star_closed"] == pytest.approx(1.0 * 30.0 * 36_000.0 / 1e6, rel=1e-15)
        assert full["k_star_census"] == pytest.approx(4.0 * 30.0 * 36_000.0 / 1e6, rel=1e-15)


class TestRefusalsAndPurity:
    def test_a_row_may_change_only_the_per_row_declarations(self):
        network = _network(4)
        platform = _platform(8)
        census = ladder.shape_census(network, platform)
        priced = ladder.price_program(network, census, platform, _facts)
        with pytest.raises(ladder.LadderDeclarationError) as refused:
            ladder.ladder_row(network, census, priced, {**platform, "weight_bits": 8}, READING)
        assert isinstance(refused.value, ToolchainRefusal) and isinstance(refused.value, ValueError)

    def test_two_declared_core_shapes_pack_schedule_and_price(self):
        """A heterogeneous chip is a chip the estimate prices: the packed count reads each core by its own members
        (formerly refused by name), and the row carries its passes and both headlines."""
        network = _network(4)
        platform = {**_platform(8), "cores": [{"max_axons": 15, "max_neurons": 16, "count": 4, "has_bias": False},
                                              {"max_axons": 16, "max_neurons": 16, "count": 4, "has_bias": False}]}
        census = ladder.shape_census(network, platform)
        tiles = ladder.packed_tiles(census, platform)
        assert tiles >= len(census.softcores)
        priced = ladder.price_program(network, census, platform, _facts, tiles=tiles)
        row = ladder.ladder_row(network, census, priced, platform, READING)
        assert row["packed_tiles"] == tiles and row["cores"] == 8 and row["passes"] >= 1
        assert all(row["headlines"][h] is not None for h in ("e2e_latency_s", "energy_per_inference_mj"))

    def test_a_program_with_no_on_chip_softcore_is_refused_by_name(self):
        """Under the spiking contract the one conv is the encoding layer and runs on the host: the
        program holds no on-chip softcore, so x_fluid and the replication have no denominator."""
        network = _network(4, _OneConv, "host_only_conv", SPIKING_PACKAGING)
        with pytest.raises(ladder.LadderGeometryError, match="no on-chip softcore") as refused:
            ladder.shape_census(network, _platform(64))
        assert isinstance(refused.value, ToolchainRefusal) and isinstance(refused.value, ValueError)

    def test_an_unschedulable_budget_is_a_row_refused_by_name(self):
        network = _network(4)
        platform = {**_platform(16), "allow_scheduling": False}  # 33 tiles, one pass, 16 cores
        census = ladder.shape_census(network, platform)
        priced = ladder.price_program(network, census, platform, _facts, tiles=F_HAND)
        row = ladder.ladder_row(network, census, priced, {**platform, "inference_batch_K": 1}, READING)
        assert row["refusal"]["name"] == ladder.LadderScheduleRefusal.__name__ and row["refusal"]["reason"]
        assert issubclass(ladder.LadderScheduleRefusal, ToolchainRefusal)
        assert issubclass(ladder.LadderScheduleRefusal, ValueError)

    def test_every_row_prints_the_conversion_certificate(self):
        row = _row(cores=8)
        assert row["conversion"]["certified"] is True and "certified" in row["conversion"]["summary"]
        absent = ladder.certificate_record(None)
        assert absent["certified"] is False and absent["summary"]

    def test_price_program_names_its_stages_in_order(self):
        network = _network(4)
        platform = _platform(8)
        census = ladder.shape_census(network, platform)
        stages: list = []
        ladder.price_program(network, census, platform, _facts, on_stage=stages.append)
        assert stages == ["pack", "schedule", "price"]

    def test_the_harness_imports_no_pipelining_torch_mapping_or_search(self):
        banned = ("mimarsinan.pipelining", "mimarsinan.torch_mapping", "mimarsinan.search")
        for path in MODULES:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                assert not [n for n in names if n.startswith(banned)], (path.name, names)
