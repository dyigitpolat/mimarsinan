"""The order of a batch (declared ``group_serves_batch``): each load of weights serves the whole batch.

A run of a program serves B inputs (``batch_pipeline_slots``, one input without it), so a batch takes several runs.
Undeclared under the batch pipeline, a run ends before the next one starts, and each run loads all weights again.
Declared, the runs of a batch take turns per load: every run executes the passes of the first load, then every run
those of the second load, and so on. So a load of weights serves every input of the batch, the next load starts after
the last run has used the one before it, and what a later load reads waits outside the chip for the whole batch.

A built program states the load that each neural stage runs on (``schedule_batch_load``, from 0 over the program). A
load starts at a stage that writes weights and holds every stage up to the next one. The passes of one input and their
order do not change.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator, List, Optional, Sequence, Tuple

#: The stage attribute of a built program: the number of the load of weights that the stage runs on.
SCHEDULE_BATCH_LOAD = "schedule_batch_load"


def batch_load(stage: Any) -> Optional[int]:
    """The load a built stage states, None where the plan does not order the batch by its loads."""
    load = getattr(stage, SCHEDULE_BATCH_LOAD, None)
    return None if load is None else int(load)


def mark_batch_loads(stages: Iterable[Any]) -> None:
    """State each neural stage's load: a stage that does not run resident starts the next one."""
    load = -1
    for stage in stages:
        if stage.kind != "neural":
            continue
        load = max(load, 0) if load >= 0 and getattr(stage, "schedule_weights_resident", False) else load + 1
        setattr(stage, SCHEDULE_BATCH_LOAD, load)


def batch_turns(stages: Sequence[Any]) -> List[Tuple[int, ...]]:
    """The turns of a program, each the stage indices that every run of the batch executes before the next turn: the
    stages of one load, or a host operation alone (it falls between two loads)."""
    turns: List[Tuple[Optional[int], List[int]]] = []
    for index, stage in enumerate(stages):
        load = batch_load(stage)
        if load is not None and turns and turns[-1][0] == load:
            turns[-1][1].append(index)
        else:
            turns.append((load, [index]))
    return [tuple(turn) for _load, turn in turns]


def batch_order(stages: Sequence[Any], runs: int) -> Iterator[Tuple[int, int]]:
    """``(run, stage index)`` in the order in which a batch of ``runs`` runs executes the program."""
    if all(batch_load(stage) is None for stage in stages):
        yield from ((r, i) for r in range(int(runs)) for i in range(len(stages)))
        return
    for turn in batch_turns(stages):
        yield from ((r, i) for r in range(int(runs)) for i in turn)
