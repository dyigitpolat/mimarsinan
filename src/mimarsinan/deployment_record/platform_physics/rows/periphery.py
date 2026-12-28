"""Physics rows: converters, row drivers and core-local memories."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import PERIPHERY, Row
from mimarsinan.deployment_record.units import AREA, DIMENSIONLESS, ENERGY, TIME

ROWS: Tuple[Row, ...] = (
    # --- periphery: converters and drivers -------------------------------------------
    ("area_per_adc", PERIPHERY, AREA, "um^2", "adc_count",
     "Silicon area of one analog-to-digital converter instance."),
    ("adc_sharing_factor", PERIPHERY, DIMENSIONLESS, "columns", "declared, not multiplied",
     "Array columns multiplexed onto one ADC; sets how many converters a crossbar needs."),
    ("e_adc_conversion", PERIPHERY, ENERGY, "pJ", "adc_conversions",
     "Energy of one analog-to-digital conversion."),
    ("t_adc_conversion", PERIPHERY, TIME, "ns", "adc_conversions",
     "Wall time of one analog-to-digital conversion."),
    ("area_per_row_driver", PERIPHERY, AREA, "um^2", "axons_physical",
     "Silicon area of one row (axon) driver."),
    ("e_row_drive", PERIPHERY, ENERGY, "pJ", "boundary_events",
     "Energy to drive one row line for one activation."),
    # [U-ENERGY class 3] Core-local memories, read and write apart.
    ("e_local_mem_read_per_byte", PERIPHERY, ENERGY, "pJ", "local_mem_read_bytes",
     "Energy of one byte read from a core's local activation memories (its input buffer and the registers that "
     "stage a row's inputs into the array): every used row's input read into the array, per evaluation step."),
    ("e_local_mem_write_per_byte", PERIPHERY, ENERGY, "pJ", "local_mem_write_bytes",
     "Energy of one byte written into a core's local activation memories (its output buffer): every used column's "
     "output written out, per evaluation step."),
)
