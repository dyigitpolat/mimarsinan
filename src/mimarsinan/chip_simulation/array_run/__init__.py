"""Deployed integer programs on arrays with write error and a converter per core, batched on a GPU."""

from mimarsinan.chip_simulation.array_run.array_executor import ArrayExecutor
from mimarsinan.chip_simulation.array_run.program import ArrayProgram, flatten_program
from mimarsinan.chip_simulation.array_run.conversion import Converter, ConverterRanges
from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError, OffGridSumError, PlanComparisonError
from mimarsinan.chip_simulation.array_run.sharing import (
    require_comparable, sharing_relation, tiles_read_together, written_copies,
)

__all__ = [
    "ArrayExecutor", "ArrayProgram", "ArrayProgramError", "Converter", "ConverterRanges", "OffGridSumError",
    "PlanComparisonError", "flatten_program", "require_comparable", "sharing_relation", "tiles_read_together",
    "written_copies",
]
