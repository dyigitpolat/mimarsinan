"""Physics rows: committing weights and connectivity, the write law and its wear."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import PROGRAMMING, Row
from mimarsinan.deployment_record.units import DATA, DIMENSIONLESS, ENERGY, TIME

ROWS: Tuple[Row, ...] = (
    ("e_program_per_byte", PROGRAMMING, ENERGY, "pJ", "reprogrammed_bytes",
     "Energy to COMMIT one byte of programming payload into the target's weight "
     "store — the write itself, beyond moving the byte onto the chip. Its own "
     "constant because the two costs differ by orders of magnitude on an NVM "
     "target (a program-verify write against a bus transfer) and because a "
     "carried activation crosses the DMA channel WITHOUT being written into the "
     "weight store: sharing one constant would charge every inference for a "
     "write that never happened. A target whose published per-byte figure "
     "already contains the write declares only one of the two."),
    ("bytes_per_connectivity_entry", PROGRAMMING, DATA, "B",
     "connectivity_entries",
     "Wire size of one connectivity (axon source span) entry in this target's format."),
    ("e_core_program", PROGRAMMING, ENERGY, "pJ", "reprogrammed_cores",
     "Fixed energy of programming one core, beyond its payload bytes."),
    # [U-C2 G-1] The time twin of e_core_program.
    ("t_core_program", PROGRAMMING, TIME, "us", "reprogrammed_cores",
     "Fixed wall time of programming one core, beyond its payload bytes: the time twin of e_core_program, read "
     "wherever the programming wall is (latency_programming_s, the write law's per-pass walls, so Pi, M and the "
     "write-bandwidth batch). An interface that writes a whole core image per reprogrammed core, whatever the "
     "program occupies, declares that image's wall here and no t_program_per_byte."),
    ("e_core_init", PROGRAMMING, ENERGY, "pJ", "segment_cores",
     "Energy to reset one core's neuron state at the start of a pass."),
    ("t_program_per_byte", PROGRAMMING, TIME, "ns", "reprogrammed_bytes",
     "Wall time to move one byte of programming payload to the chip. Declared per byte "
     "rather than as a bandwidth so the band stays monotone under multiplication."),
    ("t_core_init", PROGRAMMING, TIME, "ns", "segment_cores",
     "Wall time to reset one core's neuron state at the start of a pass."),
    # [CH-A1] The write law: what committing a cell during an inference costs and wears.
    ("e_write_per_cell", PROGRAMMING, ENERGY, "pJ", "runtime_written_cells x write_verify_iterations",
     "Energy of one write pulse into one weight cell (one program-verify iteration's write), "
     "for cells written during deployment: per period from the backing store, per inference "
     "from a producer."),
    ("e_verify_read_per_cell", PROGRAMMING, ENERGY, "pJ",
     "runtime_written_cells x write_verify_iterations",
     "Energy of the verify read after one write pulse into one cell."),
    ("write_verify_iterations", PROGRAMMING, DIMENSIONLESS, "iterations", "declared, not multiplied",
     "Mean write-verify iterations per written cell (1 for a write that needs no verify); a "
     "factor of the write energy and write time formulas."),
    ("t_write_per_unit", PROGRAMMING, TIME, "ns", "write_events x write_verify_iterations",
     "Wall time of one write step of the declared granularity (a cell, a row, a column or a "
     "core), per write-verify iteration."),
    ("t_write_setup_per_event", PROGRAMMING, TIME, "ns", "write_events",
     "Fixed wall time to open one write step (addressing, mode switch), beside its pulses."),
    ("endurance_cycles", PROGRAMMING, DIMENSIONLESS, "cycles", "declared, not multiplied",
     "Write cycles a cell sustains over its life; lifetime in inferences is endurance_cycles / "
     "(max_writes_per_cell_per_inference x pulses_per_write) (divided, not multiplied)."),
    # [U-C C-1] Endurance is counted in set and reset cycles, a write-verify write applies several pulses.
    ("pulses_per_write", PROGRAMMING, DIMENSIONLESS, "pulses", "declared, not multiplied",
     "Programming pulses one cell write applies to its cell, each counted as one cycle of endurance_cycles (a set "
     "or reset pulse): the wear of one write. Lifetime divides endurance_cycles by the most-written cell's writes "
     "per inference times pulses_per_write; a technology that declares none wears one pulse per write."),
)
