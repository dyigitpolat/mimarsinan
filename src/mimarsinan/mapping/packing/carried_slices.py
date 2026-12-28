"""The carried slices of every stage of a program, read in one sweep over its stages.

``pass_timing.carried_nodes`` answers for one stage and walks the stages before it, so a reader that asks it for every
stage takes a time that grows with the square of the pass count (a program with one stored copy of each kernel holds
tens of thousands of passes). Here each schedule segment's produced nodes grow stage by stage, and each stage reads
them once."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, FrozenSet, Sequence, Set


class CarriedNodes:
    """``carried_nodes(stages, stage)`` of every stage of ``stages``."""

    def __init__(self, stages: Sequence[Any]) -> None:
        produced: Dict[Any, Set[int]] = defaultdict(set)
        self._of: Dict[int, FrozenSet[int]] = {}
        for stage in stages:
            segment = getattr(stage, "schedule_segment_index", None)
            if stage.kind != "neural":
                continue
            if segment is not None:
                read = {int(s.node_id) for s in stage.input_map}
                self._of.setdefault(id(stage), frozenset(n for n in read if n in produced[segment]))
            produced[segment].update(int(s.node_id) for s in stage.output_map)

    def of(self, stage: Any) -> FrozenSet[int]:
        """The input nodes of ``stage`` that an earlier pass of its schedule segment produces; none for a stage outside
        the program, such as a level unit, which reads count re-encodes."""
        return self._of.get(id(stage), frozenset())
