"""When each core of a program is written: the load every neural stage runs on, and whether a batch writes it again.

A residency chain is one loading stage and the resident stages after it. Its cells are written once, by the loading
stage, however many passes read them. Between batches a core keeps its cells where the period census says so
(``period_census.rotation_rewrites``): two or more loading passes rewrite each other's unkept cores in every batch, and a
lone loading pass stays written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError
from mimarsinan.mapping.support.period_census import resident_core_indices, rotation_rewrites
from mimarsinan.mapping.support.wavefront_stages import core_ordinals


@dataclass(frozen=True)
class StageLoad:
    """The load a neural stage runs on: its chain's loading stage, that stage's cores, and per core of this stage the
    loaded core it runs on."""

    head: int
    head_cores: Any
    ordinals: Tuple[int, ...]


@dataclass(frozen=True)
class ProgramLoads:
    """Every neural stage's load by stage index, and per loading stage the cores a batch does not write again."""

    stages: Dict[int, StageLoad]
    kept: Dict[int, frozenset]
    #: The loading passes a batch runs again (0: the program stays loaded).
    writing_passes: int

    def stationary(self, head: int, core: int) -> bool:
        """Whether a loaded core keeps its cells between batches."""
        return not self.writing_passes or core in self.kept[head]


def program_loads(stages: Sequence[Any]) -> ProgramLoads:
    """The loads of a program's stages, in execution order."""
    out: Dict[int, StageLoad] = {}
    kept: Dict[int, frozenset] = {}
    head: Optional[int] = None
    writing = 0
    for index, stage in enumerate(stages):
        if stage.kind != "neural":
            continue
        if getattr(stage, "retimed_level_stages", None):
            raise ArrayProgramError(f"stage {stage.name!r} runs re-timed spiking levels; the array executor runs "
                                    "integer value programs")
        count = len(stage.hard_core_mapping.cores)
        if not getattr(stage, "schedule_weights_resident", False):
            head = index
            kept[index] = resident_core_indices(stage, count)
            if len(kept[index]) < count:
                writing += 1
        if head is None:
            raise ArrayProgramError(f"stage {stage.name!r} runs resident before any stage loads cores")
        ordinals = core_ordinals(stage, count)
        cores = stages[head].hard_core_mapping.cores
        if len(ordinals) != count or any(not 0 <= o < len(cores) for o in ordinals):
            raise ArrayProgramError(f"stage {stage.name!r} names cores its loading stage does not hold")
        out[index] = StageLoad(head, cores, ordinals)
    return ProgramLoads(out, kept, writing if rotation_rewrites(writing) else 0)
