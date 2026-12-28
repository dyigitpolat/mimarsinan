"""What every executor's run on source names shares: the program it is compared with, the rows of the run, host reads,
the program output, and the failures by named rule."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from mimarsinan.certification.program_check.report import ConditionResult, Violation
from mimarsinan.certification.program_check.source_run.names import ALWAYS_ON, SourceNames, source_arrays
from mimarsinan.certification.program_check.source_run.reading import CoreReading, output_numbers, unit_readings
from mimarsinan.certification.program_check.view import ProgramView, UnitView

CONDITION = "source-names"


class ProgramProbe:
    """One program's run on source names. ``checked`` counts the reads compared, ``failed`` the rules that broke."""

    #: Whether rows are compared step by step at the executed latencies.
    timed = False

    def __init__(self, label: str, program: Any, view: ProgramView, deliveries: Dict[int, Any], names: SourceNames,
                 result: ConditionResult) -> None:
        self.label, self.program, self.view, self.names, self.result = label, program, view, names, result
        self.deliveries = deliveries
        #: The unit of each stage the executor runs, the copy that ran and its executor.
        self.units: Dict[int, UnitView] = {}
        self.executed: Any = None
        self.flow: Any = None
        self.position = {u.index: k for k, u in enumerate(view.units)}
        self.read: Dict[Tuple[int, int], CoreReading] = {}
        self.hosts = {int(s.compute_op.id): s.compute_op for _, _, s in view.hosts if s.compute_op is not None}
        self.rows = np.arange(names.rows)
        self.unit: Optional[UnitView] = None
        self.readings: List[CoreReading] = []
        self.counts: Counter = Counter()

    def release(self, *, readings: bool) -> None:
        """Drop the copy that ran, its executor and their caches; ``readings``: keep what each core was read as."""
        self.executed, self.flow, self.units = None, None, {}
        if not readings:
            self.read = {}

    # -- failures ------------------------------------------------------------------------------------------------------
    def where(self, core: Optional[int] = None) -> str:
        unit = "" if self.unit is None else f" unit {self.unit.index} ({self.unit.stage.name})"
        return f"{self.label}{unit}" + ("" if core is None else f" core {core}")

    def fail(self, rule: str, where: str, detail: str) -> None:
        self.result.add(Violation(CONDITION, rule, where, detail))

    def compare(self, rule: str, where: str, got: torch.Tensor, want: torch.Tensor, what: str) -> bool:
        """``got`` against ``want`` ``(rows, positions)``; a difference is named by its first position's sources."""
        self.result.checked += int(want.shape[-1])
        if torch.equal(got, want):
            return True
        wrong = torch.nonzero((got != want).any(dim=0)).reshape(-1)
        at = int(wrong[0])
        self.fail(rule, where, f"{len(wrong)} of {want.shape[-1]} {what} differ, first {at}: received "
                  f"{self.names.read(got[:, at], self.rows)}, the program reads "
                  f"{self.names.read(want[:, at], self.rows)}")
        return False

    # -- the run -------------------------------------------------------------------------------------------------------
    def begin_run(self, x: torch.Tensor) -> None:
        self.rows = self.names.rows_of(x)
        slots = self.names.slots
        want = np.arange(int(self.rows[0]) % slots, self.names.rows, slots) if len(self.rows) else self.rows
        if not np.array_equal(self.rows, want):
            self.fail("input_rows", self.label, f"a run holds input rows {self.rows[:6].tolist()}, one input slot's are "
                      f"{want[:6].tolist()}")

    def begin_stage(self, stage: Any) -> None:
        self.end_stage()
        self.unit = self.units.get(id(stage))
        if self.unit is None:
            self.fail("executed_unit", self.label, f"the executor runs {getattr(stage, 'name', '?')!r}, a unit the "
                      "program's stage loop does not hold")
            self.readings = []
            return
        self.readings = unit_readings(self.unit, self.deliveries[self.unit.index], self.names, timed=self.timed)

    def end_stage(self) -> None:
        self.unit, self.readings = None, []

    def visit(self, core: int) -> CoreReading:
        assert self.unit is not None
        self.counts["cores"] += 1
        reading = self.readings[int(core)]
        self.read[(self.position[self.unit.index], int(core))] = reading
        return reading

    # -- host ops ------------------------------------------------------------------------------------------------------
    def host_wire(self, op: Any, node: int, index: np.ndarray, values: torch.Tensor) -> torch.Tensor:
        """The values a host op reads of ``node``'s stored ``values`` at ``index``, as the program's tables state."""
        return values

    def host_reads(self, op: Any) -> torch.Tensor:
        """The program's reading of every input of host op ``op`` ``(rows, inputs)``."""
        nodes, index = source_arrays(op.input_sources)
        numbers = self.names.numbers(nodes, index)
        values = self.names.values(numbers, self.rows)
        for node in np.unique(nodes[numbers > 0]).tolist():
            at = np.flatnonzero(nodes == node)
            values[:, at] = self.host_wire(op, int(node), index[at], values[:, at])
        values[:, np.flatnonzero(nodes == ALWAYS_ON)] = 1.0
        return values

    def host_kernel(self, op: Any, gathered: torch.Tensor) -> torch.Tensor:
        self.end_stage()
        mine = self.hosts.get(int(op.id))
        where = f"{self.label} host op {getattr(op, 'name', op.id)}"
        if mine is None:
            self.fail("host_read", where, "the program holds no host op of its id")
            return gathered
        self.counts["host_ops"] += 1
        self.compare("host_read", where, gathered.to(torch.float64), self.host_reads(mine).to(gathered.dtype)
                     .to(torch.float64), "host inputs")
        width = self.names.widths[int(op.id)]
        return self.names.values(self.names.numbers(np.int64(op.id), np.arange(width)), self.rows).to(gathered.dtype)

    # -- the end -------------------------------------------------------------------------------------------------------
    def output_values(self, values: torch.Tensor) -> torch.Tensor:
        """The program output the executor returns for stored ``values``."""
        return values

    def finish(self, output: torch.Tensor) -> None:
        self.end_stage()
        self.rows = np.arange(self.names.rows)
        numbers, always_on = output_numbers(self.program, self.names)
        want = self.names.values(numbers, self.rows)
        want[:, np.flatnonzero(always_on)] = 1.0
        self.compare("output_name", f"{self.label} program output", output.to(torch.float64),
                     self.output_values(want).to(torch.float64), "program outputs")
        for k, unit in enumerate(self.view.units):
            missing = [h for h, cv in enumerate(unit.cores) if cv.placements and (k, h) not in self.read]
            if missing:
                self.fail("unexecuted_core", f"{self.label} unit {unit.index} ({unit.stage.name})",
                          f"{len(missing)} core(s) no kernel ran, first {missing[0]}")
