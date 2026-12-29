"""The order of a batch (``group_serves_batch``, ``mapping/support/batch_order.py``) and the layers of one instance in
the wavefront groups (``unshared_layers_share_passes``).

Where a load serves the whole batch, every run executes the stages of one load before any run executes those of the
next one: a replay of the batch on a machine with one set of cores, one buffer that all runs share and one place per
input outside the chip reads only values of the reading input and computes only on the weights of the stage's load. A
load then costs an inference 1/K of its writes, whatever B a run serves. A layer of one instance is a key of its own,
so it shares the passes of its group. Undeclared, every plan, program and price is the one without the keys. The
outputs are the identity program's at atol 0."""

from __future__ import annotations

import inspect

import pytest
import torch

import mimarsinan.certification.randomized.cost_draws as cd
from mimarsinan.chip_simulation.value_run.int64_golden import run_golden
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.core_type_doors import platform_operand_plan_errors
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.registry.types import FieldType
from mimarsinan.deployment_record.build.pass_carry import candidate_carry_census
from mimarsinan.deployment_record.build.program_census import mapping_program_passes
from mimarsinan.deployment_record.quantities.batch_rounds import (
    NO_SPAN_IN_TURNS, SPAN_KEYS, evaluated_tiles, inferences_per_period, input_span, period_inferences)
from mimarsinan.deployment_record.quantities.declarations.write_policy import write_policy_of
from mimarsinan.deployment_record.schema import ScheduleRecord
from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec
from mimarsinan.mapping.noc import collect_noc_fragments
from mimarsinan.mapping.platform.mapping_structure import ChipCapabilities, PositionMultiplexingError
from mimarsinan.mapping.support.batch_order import SCHEDULE_BATCH_LOAD, batch_load, batch_order, batch_turns
from mimarsinan.mapping.support.group_carry import add_read, crossing_spans, group_reads, group_reloads
from mimarsinan.mapping.support.schedule.pass_carry import carry_census_from_spans
from mimarsinan.mapping.support.schedule.pass_planner import plan_program_passes, plan_segment_passes
from mimarsinan.mapping.support.wavefront_stages import input_slot, stage_groups

from unit.chip_simulation.value_run.integer_programs import assert_exact, integer_inputs
from unit.mapping.lanes.lane_planes import STEPS, TRANSFER

from . import vehicles as V
from .test_layer_copies_planner import _level, _names, _plan, chain
from .test_planes import _ladder_noc, _pipelined
from .test_shared_barriers import COPIES, PIPE, _record, _slots

SERVES, JOIN, D = "group_serves_batch", "unshared_layers_share_passes", "products_per_barrier"


class TestTheKeys:
    @pytest.mark.parametrize("key", [SERVES, JOIN])
    def test_each_is_a_cost_only_platform_key_without_a_default(self, key):
        from mimarsinan.config_schema.defaults import CONFIG_KEYS_SET, DEFAULT_PLATFORM_CONSTRAINTS

        entry = REGISTRY[key]
        assert str(entry.decision_class) == COST_ONLY and entry.type is FieldType.BOOL
        assert (entry.section, entry.group, entry.passthrough) == ("platform_constraints", "mapping_strategy", True)
        assert entry.relevant.evaluate(PIPE) and not entry.relevant.evaluate({**PIPE, "pipelined_multiplexing": False})
        assert key not in DEFAULT_PLATFORM_CONSTRAINTS and key in CONFIG_KEYS_SET
        assert key in cd.DEFERRED and cd.DEFERRED_REASONS[key]

    @pytest.mark.parametrize("key", [SERVES, JOIN])
    def test_each_is_a_yes_or_no_on_wavefront_groups(self, key):
        with pytest.raises(PositionMultiplexingError, match=f"{key} must be a bool"):
            ChipCapabilities(**PIPE, **{key: 1})
        with pytest.raises(PositionMultiplexingError, match=f"{key}.*needs pipelined_multiplexing"):
            ChipCapabilities(allow_scheduling=True, position_multiplexing=True, **{key: True})
        assert getattr(ChipCapabilities.from_platform_constraints({**PIPE, key: True}), key) is True

    def test_the_planners_take_the_layers_and_only_the_builder_takes_the_order(self):
        kwargs = ChipCapabilities.from_platform_constraints({**PIPE, SERVES: True, JOIN: True}).layout_kwargs()
        assert kwargs[JOIN] is True and SERVES not in kwargs
        for entry in (plan_segment_passes, plan_program_passes, collect_noc_fragments):
            assert inspect.signature(entry).parameters[JOIN].default is None

    def test_no_load_takes_turns_where_every_layer_stays(self):
        with pytest.raises(PositionMultiplexingError, match="every layer stays"):
            ChipCapabilities(**PIPE, **COPIES, layer_copies={"allocation": "resident"}, group_serves_batch=True)

    def test_operand_cores_refuse_it_at_the_door(self):
        errors = platform_operand_plan_errors({"cores": [{"operand": {"payload_bits": 4}}], SERVES: True})
        assert len(errors) == 1 and "group_serves_batch" in errors[0]
        assert platform_operand_plan_errors({"cores": [{"operand": {"payload_bits": 4}}], SERVES: False}) == []


class TestLayersOfOneInstance:
    def _program(self):
        """Four instances of one bank, then a layer of its own weights that reads all of them."""
        specs = _level(0, 4, 0) + [LayoutSoftCoreSpec(20, 20, latency_tag=1, segment_id=0, name="own")]
        return specs, [frozenset()] * 4 + [frozenset(range(4))]

    def test_it_joins_the_group_and_runs_as_soon_as_its_input_is_ready(self):
        """Two cores hold one copy of each layer. Three inputs take four passes each on the bank; the last layer runs
        beside the next input's passes, so it adds one pass per run and no load."""
        specs, reads = self._program()
        alone, joined = (_plan(specs, reads, 2, unshared_layers_share_passes=j, **_slots(3)) for j in (None, True))
        assert [g.pipelined for g in alone.wavefront.groups] == [True, False] and alone.pass_count == 12 + 3
        assert [g.pipelined for g in joined.wavefront.groups] == [True] and joined.pass_count == 12 + 1
        assert sum(alone.run_heads) == 2 and sum(joined.run_heads) == 1
        assert [q for q, names in enumerate(_names(joined)) if "own" in names] == [4, 8, 12]

    def test_a_group_may_end_before_it(self):
        specs, reads = self._program()
        plan = _plan(specs, reads, 1, unshared_layers_share_passes=True, wavefront_group_ends=[0])
        assert [g.levels for g in plan.wavefront.groups] == [(0,), (1,)] and plan.pass_count == 5

    @pytest.mark.parametrize("value", [None, False])
    def test_undeclared_or_false_is_the_planner_without_the_key(self, value):
        specs, reads = self._program()
        assert _plan(specs, reads, 2, unshared_layers_share_passes=value, products_per_barrier=2) == _plan(
            specs, reads, 2, products_per_barrier=2)

    def test_a_program_of_shared_layers_does_not_change(self):
        specs, reads = chain(levels=3)
        assert _plan(specs, reads, 6, unshared_layers_share_passes=True, **COPIES) == _plan(specs, reads, 6, **COPIES)


def _slot(stage):
    own = input_slot(stage)
    return 0 if own is None else int(own.slot)


def _replay(program, order, runs):
    """Execute a batch on one chip: the cores hold the weights of the last stage that wrote, the buffer holds one value
    per node and input slot for the group that made it, and a value that another group reads waits outside the chip
    for its own input. Returns the reads of a wrong or missing value and the stages on wrong weights."""
    stages, groups = program.stages, stage_groups(program.stages)
    made = {}
    for i, s in enumerate(stages):
        if s.kind == "neural":
            made.update({(_slot(s), int(o.node_id)): i for o in s.output_map})
    heads, head = {}, None
    for i, s in enumerate(stages):
        head = i if s.kind == "neural" and not s.schedule_weights_resident else head
        heads[i] = head
    loaded, buffer, outside, bad = None, {}, {}, []
    done = [set() for _ in range(runs)]
    for run, i in order:
        stage = stages[i]
        if stage.kind != "neural":
            continue
        if heads[i] == i:       # the first run of a load writes it, the others find it in place
            if loaded != i and run != 0:
                bad.append(("weights", run, i))
            loaded = i
        elif loaded != heads[i]:
            bad.append(("weights", run, i))
        for r in stage.input_map:
            key = (_slot(stage), int(r.node_id))
            if key not in made:
                continue
            same = groups[made[key]] is not None and groups[made[key]] == groups[i]
            if (buffer.get(key) if same else (run if (run, key) in outside else None)) != run:
                bad.append(("value", run, i))
        for o in stage.output_map:
            key = (_slot(stage), int(o.node_id))
            buffer[key] = run
            outside[(run, key)] = True
        done[run].add(i)
    neural = {i for i, s in enumerate(stages) if s.kind == "neural"}
    return bad + [("missing", r, sorted(neural - d)) for r, d in enumerate(done) if d != neural]


@pytest.fixture(scope="module")
def block():
    return V.lane_program("block")


def _built(block, count, b, **keys):
    return V.build(block.ir, V.cores(count), True, **{**COPIES, **_slots(b), SERVES: True, JOIN: True, D: 3, **keys})


class TestTheOrder:
    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("count", [8, 3])
    def test_each_load_serves_every_run_before_the_next_load(self, block, count, b):
        program = _built(block, count, b)
        loads = [batch_load(s) for s in V.neural(program)]
        assert loads == sorted(loads) and loads[0] == 0
        assert max(loads) + 1 == sum(not s.schedule_weights_resident for s in V.neural(program))
        if count == 3:
            assert max(loads) > 0
        for runs in (1, 2, 4):
            order = list(batch_order(program.stages, runs))
            assert len(order) == len(set(order)) == runs * len(program.stages)
            assert _replay(program, order, runs) == []
            served = [batch_load(program.stages[i]) for _r, i in order if program.stages[i].kind == "neural"]
            assert served == sorted(served)

    def test_the_replay_names_a_run_that_starts_before_the_one_before_it_has_read(self, block):
        program = _built(block, 3, 3)
        turns = batch_turns(program.stages)
        cut = [(r, i) for turn in turns for half in (turn[:len(turn) // 2], turn[len(turn) // 2:]) for r in (0, 1)
               for i in half]
        assert any(kind == "value" for kind, *_ in _replay(program, cut, 2))
        run_by_run = [(r, i) for r in (0, 1) for i in range(len(program.stages))]
        assert any(kind == "weights" for kind, *_ in _replay(program, run_by_run, 2))

    def test_without_the_key_each_run_loads_again_and_no_stage_or_record_states_a_load(self, block):
        program = _built(block, 3, 3, **{SERVES: None})
        assert not any(hasattr(s, SCHEDULE_BATCH_LOAD) for s in program.stages)
        assert list(batch_order(program.stages, 2))[:2] == [(0, 0), (0, 1)]
        assert all("batch_load" not in s for s in _record(program).to_dict()["stages"])
        declared = _built(block, 3, 3)
        for stage in declared.stages:
            if hasattr(stage, SCHEDULE_BATCH_LOAD):
                delattr(stage, SCHEDULE_BATCH_LOAD)
        assert _record(declared).to_dict() == _record(program).to_dict()   # the passes do not depend on the order

    def test_the_record_states_the_loads(self, block):
        program = _built(block, 3, 3)
        record = _record(program)
        assert [s.batch_load for s in record.segments()] == [batch_load(s) for s in V.neural(program)]
        assert ScheduleRecord.from_dict(record.to_dict()) == record

    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("count", [8, 3])
    def test_a_value_program_equals_the_identity_program_and_the_golden(self, block, count, b):
        program = _built(block, count, b)
        x = integer_inputs(block, 7)
        want = V.value(block.identity().hybrid_mapping, x)
        assert_exact(V.value(program, x), want)
        codes, steps = run_golden(program, x)
        assert_exact(torch.as_tensor(codes * steps), want)


class TestThePrice:
    def test_a_load_serves_the_batch_whatever_a_run_serves(self):
        assert [inferences_per_period(64, b, serves) for b in (None, 16) for serves in (False, True)] == [64, 64, 16, 64]
        assert period_inferences({"inference_batch_K": 64, "batch_pipeline_slots": 16}) == 16
        platform = {"inference_batch_K": 64, "batch_pipeline_slots": 16, SERVES: True}
        assert period_inferences(platform) == 64
        policy = write_policy_of(platform)
        assert policy.inferences_per_period == 64 and policy.runs_per_inference == 4 / 64
        assert write_policy_of({**platform, SERVES: False}).inferences_per_period == 16

    def test_the_span_of_an_input_is_withheld_where_runs_take_turns(self, block):
        rows = mapping_program_passes(_built(block, 3, 3)).rows
        assert input_span(rows, lambda _r: 1, evaluated_tiles, True) == ({}, {k: NO_SPAN_IN_TURNS for k in SPAN_KEYS})
        assert set(input_span(rows, lambda _r: 1, evaluated_tiles)[0]) == set(SPAN_KEYS)


class TestValuesThatCrossGroups:
    """A value of width 10 made at pass 1 of group 0, read at passes 3 and 5 of group 3 and at pass 6 of group 6."""

    READS = ((7, 10, 1, False, ((3, 3, 5), (6, 6, 6))),)
    GROUPS = (0, 0, 0, 3, 3, 3, 6)

    def test_it_takes_room_where_it_is_made_and_from_the_first_to_the_last_read_of_each_group(self):
        assert crossing_spans(self.READS, self.GROUPS) == [(7, 10, 1, 1), (7, 10, 3, 5), (7, 10, 6, 6)]
        outside = crossing_spans(((7, 10, 1, False, ((None, 6, 6),)),), (0, 0, 0, 3, 3, 3, None))
        assert outside == [(7, 10, 1, 1)]                 # a pass outside every group states no room of a group

    def test_a_value_that_its_own_group_reads_too_states_that_stay_once(self):
        reads = tuple((n, w, a, True, spans) for n, w, a, _own, spans in self.READS)
        assert crossing_spans(reads, self.GROUPS) == [(7, 10, 3, 5), (7, 10, 6, 6)]

    def test_the_reads_are_grouped_by_the_group_that_reads(self):
        out = {}
        for reader in (6, 2, 5, 3):
            add_read(out, "v", 7, 10, 1, reader, self.GROUPS)
        add_read(out, "inside", 8, 4, 3, 4, self.GROUPS)
        assert group_reads(out) == ((7, 10, 1, True, ((3, 3, 5), (6, 6, 6))),)

    def test_each_further_group_loads_it_once_more(self):
        assert group_reloads(self.READS) == [(7, 10, 6)]

    def test_the_peak_of_the_buffer_counts_it(self):
        own = ((8, 4, 3, 4),)
        census = carry_census_from_spans(((7, 10, 1, 6), *own), boundary_count=7, timesteps=1, transfer="collapse",
                                         groups=self.GROUPS, own_reads=own, intervals=(0, 0, 1, 2, 2, 3, 4),
                                         crossing_reads=self.READS)
        assert census["onchip_peak_live_elements"] == 14
        base = carry_census_from_spans(((7, 10, 1, 6), *own), boundary_count=7, timesteps=1, transfer="collapse",
                                       groups=self.GROUPS, own_reads=own, crossing_reads=self.READS)
        assert base["onchip_peak_live_elements"] == 4     # a barrier after every pass: the count as before

    @pytest.mark.parametrize("b", [None, 3])
    @pytest.mark.parametrize("d", [2, 5])
    def test_both_planes_state_one_carry(self, d, b):
        from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline

        platform, program = _pipelined("residual", "groups", "copies")
        platform.update({D: d, JOIN: True, SERVES: True}, **_slots(b))
        scheduled, specs = _ladder_noc(program, platform, 10)
        mapping = build_hybrid_mapping_for_pipeline(program.ir, platform)
        candidate = candidate_carry_census(specs, scheduled.noc, timesteps=STEPS, pass_transfer=TRANSFER)
        record = _record(mapping)
        assert (record.pass_count, record.sync_count) == scheduled.noc.schedule_census
        assert {k: getattr(record.carry, k) for k in ("boundary_in_bytes", "boundary_out_bytes", "peak_live_bytes")} == {
            k: candidate[k] for k in ("boundary_in_bytes", "boundary_out_bytes", "peak_live_bytes")}
        assert max(g.onchip_peak_live_elements for g in record.wavefronts) == candidate["onchip_peak_live_elements"]
        built, planned = mapping_program_passes(mapping), scheduled.facts.passes
        assert built.boundary_widths == planned.boundary_widths
