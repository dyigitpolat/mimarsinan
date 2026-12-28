"""A packed program read once: its writes, its tiles and its reads, flattened for the array executor."""

from mimarsinan.chip_simulation.array_run.program.array_program import ArrayProgram
from mimarsinan.chip_simulation.array_run.program.flatten import flatten_program

__all__ = ["ArrayProgram", "flatten_program"]
