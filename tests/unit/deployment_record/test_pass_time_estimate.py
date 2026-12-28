"""The measured pass-time law as a compute-time law of the estimate (``platform_physics/pass_time``): a chip driven pass
by pass takes its clock times the device cycles of its passes. The cycles equal the card's measured ones from a pass's
own counts, and a candidate models the counts from its declared activity. Undeclared, no price changes."""

from __future__ import annotations

import dataclasses

import pytest

from mimarsinan.deployment_record.build.write_census import PassRow, ProgramPasses
from mimarsinan.deployment_record.cost.absolute import price_absolute
from mimarsinan.deployment_record.cost.absolute.metrics import resolved_physics
from mimarsinan.deployment_record.cost.compute_time import PASS_LAW, compute_law, pass_compute_walls
from mimarsinan.deployment_record.introspection.scaling_ladder_law import PIPELINED_PASS_BY_PASS, layer_pipelined
from mimarsinan.deployment_record.objectives.context import candidate_context_from_platform
from mimarsinan.deployment_record.platform_physics import PlatformPhysics, get_platform_physics
from mimarsinan.deployment_record.platform_physics.pass_time import (
    GENERATED, PUBLISHED, PassTimeDeclaration, PassTimeError, pass_time_block)
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks, resolve_platform_physics
from mimarsinan.deployment_record.quantities.declarations.device_cycles import (
    core_pass_cycles, law_of, modeled_device_cycles)
from mimarsinan.deployment_record.quantities.from_candidate import from_candidate
from mimarsinan.mapping.platform.target_expansion import expand_target
from unit.chip_simulation.test_odin_pass_time_law import MEASURED

CLOCK = 100e6
SOURCE = "card sessions of 2026-12-10"
STOCK, WIDE, LOOP = (256, 256, 4), (1024, 256, 8), (512, 16, 8)


def _physics(core=PUBLISHED, **more):
    return resolve_platform_physics("odin", merge_override_blocks({"card": pass_time_block(core, CLOCK, SOURCE), **more}))


def _declared(core):
    return PassTimeDeclaration(core=core, citation=SOURCE)


def _row(extents, steps=17, resident=False, segment=0):
    return PassRow(segment_index=segment, resident=resident, core_cells=tuple(r * c for r, c in extents),
                   marks=frozenset(), core_extents=tuple(extents), compute_steps=steps)


def _platform(geometry=STOCK, core=PUBLISHED, physics=None, count=1, **more):
    axons, neurons, bits = geometry
    return {"cores": [{"max_axons": axons, "max_neurons": neurons, "count": count}], "weight_bits": bits,
            "simulation_steps": 16, "activity_factor": 0.1,
            "platform_physics_resolved": (physics or _physics(core)).to_dict(), **more}


def _view(rows, platform):
    context = candidate_context_from_platform(platform, passes=ProgramPasses(rows=tuple(rows)), latency_steps=34,
                                              host_macs=0, onchip_macs=1, compute_op_count=0)
    return context, from_candidate(layout=None, chip_param_capacity=None, total_params=None,
                                   host_side_segment_count=None, context=context)


class TestTheCyclesOfOnePass:
    @pytest.mark.parametrize("core,geometry,rows,used,steps,events,spikes,settle,measured", [
        (GENERATED, WIDE, 700, 128, 19, 314, 11, 0, 86_924), (GENERATED, WIDE, 700, 128, 19, 1352, 22, 0, 367_272),
        (GENERATED, WIDE, 700, 128, 18, 228, 816, 0, 70_131), (GENERATED, LOOP, 300, 16, 18, 215, 100, 0, 7_613),
        (GENERATED, LOOP, 300, 16, 19, 288, 17, 0, 9_152),
        # The published core: 675 deliveries of which 18 are time references; its declared barrier (2,704,446 cycles
        # over 18 steps) stands in for the estimate's one-spike bound (256 rows and 120 neurons: 148,704 a step).
        (PUBLISHED, STOCK, 256, 120, 18, 657, 855, 2_704_446 - 18 * 148_704, 3_127_514),
    ])
    def test_a_pass_s_own_counts_give_the_card_s_cycles(self, core, geometry, rows, used, steps, events, spikes,
                                                        settle, measured):
        cycles = core_pass_cycles(_declared(core), geometry, rows=rows, used_neurons=used, steps=steps,
                                  input_events=events, output_spikes=spikes)
        assert cycles + settle == measured

    def test_the_published_law_refuses_another_geometry_by_name(self):
        with pytest.raises(PassTimeError, match="256 x 256"):
            core_pass_cycles(_declared(PUBLISHED), WIDE, rows=1, used_neurons=1, steps=1, input_events=0,
                             output_spikes=0)


class TestTheEstimate:
    ROWS = [_row([(200, 100)]), _row([(100, 10)])]

    def test_the_passes_take_turns_at_the_declared_clock(self):
        """Two passes of the published core at S 16 and activity 0.1: 320 + 160 events of 519 cycles beside 34 time
        references, 160 + 16 spikes of 12, their CLEARs, drain bounds and constants."""
        _context, view = _view(self.ROWS, _platform())
        clear = 172 * ((3 * 100 + 2) + (3 * 10 + 2))
        barrier = 17 * ((200 + 32) * 513 + 8 * 100 + (100 + 32) * 513 + 8 * 10)
        cycles = (320 + 160 + 34) * 519 + (160 + 16) * 12 + clear + barrier + 2 * 3 + 34 * 12
        assert view.get("device_cycles").value == pytest.approx(cycles)
        assert view.get("device_cycles").provenance == "modeled"
        terms = {t.name: t for t in price_absolute(view, _physics()).terms}
        assert terms["e2e_latency_s"].value == pytest.approx(cycles / CLOCK)
        assert "pass-time law" in terms["e2e_latency_s"].source

    def test_a_generated_core_s_estimate_follows_its_geometry(self):
        rows = [_row([(400, 16), (400, 16)]), _row([(32, 10)])]
        _context, view = _view(rows, _platform(LOOP, GENERATED, count=2))
        per = [(1.6 * r * (16 + 14) + 1.6 * c * 8 + 7 * 18 + 3 + 17 * (5 + 8)) for r, c in ((400, 16),) * 2 + ((32, 10),)]
        assert view.get("device_cycles").value == pytest.approx(sum(per))

    def test_a_program_load_streams_the_core_s_whole_image(self):
        """The wall of programming a core is the law's program stream at the declared core, in place of the chip's."""
        _context, view = _view(self.ROWS, _platform())
        physics = resolved_physics(view, _physics(), None)[0]
        assert physics.band("t_core_program").nominal == pytest.approx(6_345_252 / CLOCK)
        _context, wide = _view([_row([(700, 128)])], _platform(WIDE, GENERATED))
        assert resolved_physics(wide, _physics(GENERATED), None)[0].band("t_core_program").nominal == pytest.approx(
            460_558 / CLOCK)
        stated = {"load": {"t_core_program": {"nominal": 1.0, "unit": "ms", "note": "the run's own"}}}
        assert resolved_physics(view, _physics(**stated), None)[0].band("t_core_program").nominal == 1e-3

    def test_a_resident_pass_and_a_streamed_one_differ_by_that_load(self):
        from unit.deployment_record.load_census_fixtures import written_program

        _context, view = _view(self.ROWS, _platform())
        terms = {t.name: t.value for t in price_absolute(
            view, _physics(), loads=written_program((500,), (500,), granularity="cell")).terms}
        assert terms["latency_programming_s"] == pytest.approx(2 * 6_345_252 / CLOCK)

    def test_a_view_that_counts_no_pass_refuses_the_program_wall_too(self):
        """Never the description's own wall beside the declared law."""
        from unit.deployment_record.load_census_fixtures import written_program

        _context, view = _view(self.ROWS, _platform(activity_factor=0.0))
        pricing = price_absolute(view, _physics(), loads=written_program((500,), (500,), granularity="cell"))
        refused = {r.name: r.reason for r in pricing.refusals}
        assert "declares no write time" in refused["latency_programming_s"]

    @pytest.mark.parametrize("change,why", [
        ({"activity_factor": 0.0}, "activity_factor"), ({"weight_bits": None}, "weight width"),
        ({"cores": [{"max_axons": 256, "max_neurons": 256}, {"max_axons": 64, "max_neurons": 64}]}, "one declared core")])
    def test_what_the_plane_cannot_count_is_refused_by_name(self, change, why):
        _context, view = _view(self.ROWS, _platform(**change))
        assert not view.has("device_cycles")
        refused = {r.name: r.reason for r in price_absolute(view, _physics()).refusals}
        assert why in refused["e2e_latency_s"] and "device_cycles" in refused["e2e_latency_s"]

    def test_a_pass_without_extents_or_steps_is_refused_by_name(self):
        for row in (dataclasses.replace(self.ROWS[0], core_extents=None),
                    dataclasses.replace(self.ROWS[0], compute_steps=None)):
            cycles, why = modeled_device_cycles(ProgramPasses(rows=(row,)), _platform(), _declared(PUBLISHED),
                                                window=16, activity=0.1)
            assert cycles is None and "used rows" in why

    def test_no_write_hides_behind_its_compute_and_no_layer_pipeline_shortens_it(self):
        census = type("Census", (), {"passes": ()})()
        walls, why = pass_compute_walls(_physics(), census)
        assert walls is None and "pass by pass" in why
        reading = layer_pipelined([1.0, 2.0, 3.0], 34, multiplexed=False, passes=2, compute_law=PASS_LAW)
        assert reading == {"layer_pipelined_bound_s": [1.0, 2.0, 3.0], "layer_pipelined_label": PIPELINED_PASS_BY_PASS}


class TestTheShippedDescriptionOfTheCard:
    """``odin_fpga``: the published core on the FPGA card, by its measured law and its clock."""

    @pytest.mark.parametrize("events,spikes,clear_words,steps,barrier,streams,measured", [
        row[1:] for row in MEASURED if row[0] == "odin_stock_256x256"])
    def test_it_gives_the_measured_time_of_every_recorded_pass(self, events, spikes, clear_words, steps, barrier,
                                                               streams, measured):
        physics = get_platform_physics("odin_fpga")
        law = law_of(physics.pass_time_law, *STOCK)
        cycles = law.cycles(input_events=events, output_spikes=spikes, clear_writes=clear_words // law.clear_write_words,
                            barrier_cycles=barrier, time_steps=steps, streams_program=streams)
        assert cycles == measured
        assert cycles * physics.band("t_device_cycle").nominal == pytest.approx(measured / CLOCK, rel=1e-12)

    def test_the_estimate_prices_the_time_and_refuses_the_energy_and_the_area_of_the_silicon(self):
        """A run on ODIN names the description, and its time is the time of the declared block."""
        note = {"value": "odin_fpga", "note": "the core on the FPGA card"}
        named = expand_target({}, {"target": "odin", "target_overrides": {"platform_physics_profile": note}},
                              write_derived=True)[1]["platform_physics_profile"]
        shipped = resolve_platform_physics(named, None)
        assert compute_law(shipped) == PASS_LAW
        _context, view = _view(TestTheEstimate.ROWS, _platform(physics=shipped))
        pricing, declared = price_absolute(view, shipped), price_absolute(view, _physics())
        time, block = ({t.name: t.value for t in p.terms}["e2e_latency_s"] for p in (pricing, declared))
        assert time == pytest.approx(block, rel=1e-12)
        assert {"energy_per_inference_mj", "chip_area_mm2"} <= {r.name for r in pricing.refusals}

    def test_the_description_of_the_silicon_states_no_law(self):
        assert get_platform_physics("odin").pass_time_law is None


class TestTheDeclaration:
    def test_it_takes_precedence_and_round_trips(self):
        physics = _physics()
        assert compute_law(physics) == PASS_LAW and compute_law(get_platform_physics("odin")) == "t_synaptic_op"
        assert PlatformPhysics.from_dict(physics.to_dict()) == physics
        assert "pass_time_law" not in get_platform_physics("odin").to_dict()

    def test_a_law_without_its_clock_is_refused_by_name(self):
        physics = dataclasses.replace(get_platform_physics("odin"), pass_time_law=_declared(PUBLISHED))
        _context, view = _view([_row([(200, 100)])], _platform(physics=physics))
        refused = {r.name: r.reason for r in price_absolute(view, physics).refusals}
        assert "without t_device_cycle" in refused["e2e_latency_s"]

    @pytest.mark.parametrize("data", [{"core": "loihi", "note": "x"}, {"core": PUBLISHED}, "published",
                                      {"core": PUBLISHED, "note": "x", "clock": 1}])
    def test_a_malformed_one_refuses_by_name(self, data):
        with pytest.raises(PassTimeError):
            PassTimeDeclaration.from_dict(data)

    def test_undeclared_the_odin_estimate_is_unchanged(self):
        """No quantity, no wall and no law of it: the plain profile prices by its synaptic operations."""
        plain = get_platform_physics("odin")
        context, view = _view([_row([(200, 100)])], _platform(physics=plain))
        assert context.device_cycles is None and context.device_cycles_withheld is None
        assert not view.has("device_cycles") and view.withheld_reason("device_cycles") is None
        assert resolved_physics(view, plain, None)[0] == plain
        refused = {r.name: r.reason for r in price_absolute(view, plain).refusals}
        assert refused["e2e_latency_s"].startswith("t_synaptic_op is declared")
