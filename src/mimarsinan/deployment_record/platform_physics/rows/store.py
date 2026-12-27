"""Physics rows: the backing store and the on-chip carry buffer: bytes on and off the chip."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import PROGRAMMING, Row, over_walls
from mimarsinan.deployment_record.units import AREA, ENERGY, POWER, TIME

ROWS: Tuple[Row, ...] = (
    # --- programming: getting weights and connectivity onto the chip ------------------
    ("e_dma_per_byte", PROGRAMMING, ENERGY, "pJ",
     "reprogrammed_bytes | carry_in_bytes",
     "Energy to move one byte ONTO the chip over the target's DMA channel — "
     "programming payloads (per program load) and the host's re-injected "
     "pass-boundary trains (per inference) alike. [U-J4] The chip's backing-store "
     "row: beside the host-chip link (an edge host's rows) it prices only bytes from "
     "the chip's own store, never a byte that crosses the link (hosts.store); "
     "without link rows it is the chip's one channel, as before. [U-J5] Unless "
     "the chip description places it in a chip-internal buffer every arriving "
     "byte passes (transfer_rows, hosts.transfer): every byte entering that "
     "buffer pays it, crossing the link or not."),
    ("e_readout_per_byte", PROGRAMMING, ENERGY, "pJ", "carry_out_bytes",
     "Energy to move one byte OFF the chip: the pass-boundary emissions the "
     "host reads back. Its own constant because the readout path need not "
     "cost what the inbound DMA path costs; a target that does not declare it "
     "prices no readout term rather than borrowing the inbound number. [U-J4] "
     "Beside the host-chip link it prices only bytes written back to the chip's own "
     "store, never a byte that leaves over the link (hosts.store), unless [U-J5] "
     "the chip description places it in a chip-internal buffer (transfer_rows)."),
    ("p_store_idle", PROGRAMMING, POWER, "mW", over_walls(),
     "Power of a chip-owned backing store's declared memory devices in self refresh, over every priced chip time: "
     "the store keeps its data while the chip runs. Derived from the devices the store declares (store_devices); a "
     "store that declares none, or 0, prices none."),
    ("e_store_active_per_byte", PROGRAMMING, ENERGY, "pJ", "reprogrammed_bytes | carry_in_bytes | carry_out_bytes",
     "Energy the declared store devices and their ports draw above self refresh while one byte moves, beside the "
     "byte's own transfer energy (e_dma_per_byte, e_readout_per_byte)."),
    ("t_store_per_byte", PROGRAMMING, TIME, "ns", "reprogrammed_bytes | carry_in_bytes | carry_out_bytes",
     "Wall time one byte takes over the declared store devices: a value kept in the store crosses it once each way, "
     "and a weight payload streams at the slower of it and the chip's write port."),
    ("e_carry_buffer_per_byte", PROGRAMMING, ENERGY, "pJ", "carry_onchip_bytes",
     "[U-F4] Energy of one byte access of a declared on-chip carry buffer (a carried byte is written once and read "
     "once; carry_onchip_bytes counts both accesses): the buffer's own figure, priced only where the chip declares "
     "carry_buffer_bytes; a target that does not declare it (with its source) refuses the energy by name rather "
     "than borrowing another store's figure. [U-G] An SRAM's access energy depends on its size: a profile may state "
     "it over capacity (its carry_buffer table's rows), read at the declared capacity, refused by name elsewhere."),
    ("p_carry_buffer_static_per_byte", PROGRAMMING, POWER, "nW", over_walls("carry_buffer_capacity_bytes"),
     "[U-F4] Static (leakage) power of one declared byte of the on-chip carry buffer while the chip is powered, "
     "priced on the capacity the chip declares (carry_buffer_bytes), filled or not; a target declaring the buffer "
     "without it (with its source) refuses the energy by name."),
    ("area_carry_buffer_per_byte", PROGRAMMING, AREA, "um^2", "carry_buffer_capacity_bytes",
     "[U-F4] Silicon area of one declared byte of the on-chip carry buffer, beside the compute footprint on either "
     "area path; a target declaring the buffer without it (with its source) refuses the chip area by name."),
)
