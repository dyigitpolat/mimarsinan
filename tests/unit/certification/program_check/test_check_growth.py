"""The static check on a program of tens of thousands of passes: the carried slices of every stage come from one sweep
over the stages (equal to ``carried_nodes`` stage by stage), the recorder keeps no storage a run has freed, and one
executor is held at a time. The work is counted, not timed."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils._pytree import tree_leaves

from mimarsinan.certification.program_check.report import ESTABLISHED
from mimarsinan.certification.program_check.source_run.run import DeployedExecutor
from mimarsinan.certification.program_check.value_flow import recorder as RC
from mimarsinan.mapping.packing.carried_slices import CarriedNodes
from mimarsinan.mapping.packing.pass_timing import carried_nodes

from unit.certification.program_check import programs as P
from unit.certification.program_check import source_run_vehicles as S

PROGRAMS = {"streamed": P.streamed_multipass, "windowed": P.windowed_multipass, "planned": P.residency_planned,
            "coalesced": P.coalesced, "value": P.value_program}


class _Counted:
    """A synthetic stage whose slices are counted each time they are read."""

    kind = "neural"
    read = 0

    def __init__(self, k: int, segment) -> None:
        self.schedule_segment_index = segment
        self._in = [SimpleNamespace(node_id=n) for n in range(max(0, k - 2), k)]
        self._out = [SimpleNamespace(node_id=k)]

    @property
    def input_map(self):
        _Counted.read += len(self._in)
        return self._in

    @property
    def output_map(self):
        _Counted.read += len(self._out)
        return self._out


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_the_sweep_answers_every_stage_as_the_walk_does(name):
    program = PROGRAMS[name]()[0]
    carried = CarriedNodes(program.stages)
    assert [carried.of(s) for s in program.stages] == [carried_nodes(program.stages, s) for s in program.stages]
    outside = P.neural(P.clone(program))[-1]
    assert carried.of(outside) == carried_nodes(program.stages, outside) == set()


@pytest.mark.parametrize("segment", (lambda k: 0, lambda k: k // 7, lambda k: k % 3, lambda k: None),
                         ids=("one", "runs", "interleaved", "none"))
def test_the_sweep_reads_each_slice_once(segment):
    stages = [_Counted(k, segment(k)) for k in range(400)]
    slices = sum(len(s._in) + len(s._out) for s in stages)
    _Counted.read = 0
    carried = CarriedNodes(stages)
    of = [carried.of(s) for s in stages]
    assert _Counted.read <= slices
    assert of == [carried_nodes(stages, s) for s in stages]


@pytest.mark.parametrize("tree", (
    None, 3, "x", (), torch.ones(1), [torch.ones(1), None], (torch.ones(2), [torch.ones(3), 1.0], {"a": torch.ones(4)}),
    torch.return_types.max((torch.ones(1), torch.zeros(1))), {"b": (torch.ones(1),), "a": torch.zeros(2)},
    ((torch.ones(1), slice(0, 2), torch.float32), {}),
))
def test_the_tensors_of_a_tree_are_its_tensor_leaves(tree):
    want = [leaf for leaf in tree_leaves(tree) if isinstance(leaf, torch.Tensor)]
    assert [id(t) for t in RC.tensors_of(tree)] == [id(t) for t in want]


def test_the_recorder_forgets_freed_storages_and_no_other(monkeypatch):
    monkeypatch.setattr(RC, "SWEEP_FROM", 32)
    x, kept, most = torch.ones(4), [], 0
    with RC.recorded(x) as recorder:
        for k in range(600):
            y = x.clone()
            if k % 60 == 0:
                kept.append(y)
            most = max(most, len(recorder._values))
        assert most <= 64 and all(recorder.holds(t) for t in (x, *kept))
        assert not any(recorder.holds(torch.zeros(4)) for _ in range(50)), "a reused address holds no value"
        float(kept[0][0])
    assert recorder.moves >= 600 and recorder.undeclared and not recorder._values


def test_equal_functions_of_two_modules_are_two_sites():
    source = "def read(v):\n    return float(v[0])\n"
    modules = []
    for name in ("mimarsinan.one", "mimarsinan.two"):
        module = {"__name__": name}
        exec(compile(source, "same", "exec"), module)
        modules.append(module)
    assert modules[0]["read"].__code__ == modules[1]["read"].__code__
    x = torch.ones(2)
    with RC.recorded(x) as recorder:
        for module in modules:
            module["read"](x)
    assert {module for module, _, _ in recorder.undeclared} == {"one.py", "two.py"}


def test_the_first_programs_executor_is_dropped_before_the_second_runs():
    program, ir = P.value_program()
    alive, seen = [], []

    def flow(held):
        gc.collect()
        seen.append(sum(ref() is not None for ref in alive))
        built = S.VALUE_EXECUTOR.flow(held)
        alive.append(weakref.ref(built))
        return built

    report = P.run(program, ir, P.decl("value_integer"), executor=DeployedExecutor(flow))
    assert report.results["value-flow"].status == ESTABLISHED
    assert len(alive) == 2 and seen == [0, 0]
