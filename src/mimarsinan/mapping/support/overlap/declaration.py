"""The declaration of overlapped writes and transfers (``write_bytes_beside_pass``, ``transfer_bytes_beside_pass``).

Undeclared, no core is written and no value moves between the chip and its store while cores compute. Declared, a plan
may write up to W bytes of weights beside each pass into cores that compute nothing in the pass's barrier interval, and
may move up to T bytes of carried values beside each pass. The write port and the store serve one byte at a time, so the
two share a pass's time: w written and m moved bytes fit beside q passes where w / W + m / T <= q."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from mimarsinan.mapping.support.plan_declarations import (
    GROUP_SERVES_BATCH, PRODUCTS_PER_BARRIER, PositionMultiplexingError, stationary_layers)

WRITE_BYTES = "write_bytes_beside_pass"
TRANSFER_BYTES = "transfer_bytes_beside_pass"


class OverlapError(PositionMultiplexingError):
    """A declared overlap the toolchain cannot plan, state or price exactly; the message names why."""


@dataclass(frozen=True)
class OverlapBudget:
    """What a plan assumes beside its passes: the bytes of weights and of carried values beside one pass (None: that
    kind never overlaps), the runs of a batch, the chip's cores, the bytes of one core row (a write stops between two
    rows), the bits of a weight and of a carried value and the on-chip buffer's bytes (None: undeclared)."""

    write_bytes: Optional[int]
    transfer_bytes: Optional[int]
    runs: int
    cores: int
    row_bytes: int
    weight_bits: int
    value_bits: Optional[int] = None
    buffer_bytes: Optional[int] = None

    def room(self, passes: int, moved: int) -> int:
        """The bytes of weights that fit beside ``passes`` passes and ``moved`` bytes of carried values."""
        if self.write_bytes is None:
            return 0
        if self.transfer_bytes is None:
            return int(passes) * self.write_bytes
        return max(0, (int(passes) * self.transfer_bytes - int(moved)) * self.write_bytes // self.transfer_bytes)

    def value_size(self, values: int) -> int:
        """The bytes of ``values`` carried values."""
        if self.value_bits is None:
            raise OverlapError(f"{TRANSFER_BYTES}: the platform declares no activation_bits, so a carried value has no size")
        return -((int(values) * self.value_bits) // -8)


def refuse_overlap(write_bytes: Any, transfer_bytes: Any, *, products_per_barrier: Any = None,
                   group_serves_batch: Any = None, layer_copies: Any = None) -> None:
    """The one rule of the two keys: positive integers, on a plan whose loads each serve the whole batch and whose
    passes share barriers, without layers that stay on the chip over every load."""
    for key, value in ((WRITE_BYTES, write_bytes), (TRANSFER_BYTES, transfer_bytes)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise OverlapError(f"{key} must be an integer >= 1, got {value!r}")
        if not group_serves_batch:
            raise OverlapError(f"{key} states what the chip writes or moves while a load of weights serves the batch: it "
                               f"needs {GROUP_SERVES_BATCH}")
        if products_per_barrier is None or products_per_barrier < 2:
            raise OverlapError(f"{key} assigns writes and transfers to the intervals between barriers: it needs "
                               f"{PRODUCTS_PER_BARRIER} of at least 2")
        if stationary_layers(layer_copies):
            raise OverlapError(f"{key} and layer_copies stationary are declared together: a kept core is written once for "
                               "every batch, and the write schedule states one batch; refused")


def overlap_budget(platform: Mapping[str, Any]) -> Optional[OverlapBudget]:
    """The budget a platform declares, None without either key. The schedule states every run of a batch, so it needs
    ``inference_batch_K``; it states the core that takes each write, so it needs one core type."""
    write, transfer = platform.get(WRITE_BYTES), platform.get(TRANSFER_BYTES)
    if write is None and transfer is None:
        return None
    refuse_overlap(write, transfer, products_per_barrier=platform.get(PRODUCTS_PER_BARRIER),
                   group_serves_batch=platform.get(GROUP_SERVES_BATCH), layer_copies=platform.get("layer_copies"))
    key = WRITE_BYTES if write is not None else TRANSFER_BYTES
    batch = platform.get("inference_batch_K")
    if batch is None:
        raise OverlapError(f"{key}: the schedule states each run of a batch, and the run declares no inference_batch_K")
    if str((platform.get("write_overlap") or {}).get("mode", "serial")) != "serial":
        raise OverlapError(f"{key} and write_overlap mode 'overlapped' each state how writes hide behind computation; "
                           "declare one of them")
    cores = [ct for ct in platform.get("cores") or ()]
    if len({(ct.get("max_axons"), ct.get("max_neurons")) for ct in cores}) != 1:
        raise OverlapError(f"{key}: the schedule places each load on the cores of one type, and this chip declares "
                           f"{len(cores)} core types")
    if transfer is not None and platform.get("activation_bits") is None:
        raise OverlapError(f"{TRANSFER_BYTES}: the platform declares no activation_bits, so a carried value has no size")
    if platform.get("weight_bits") is None:
        raise OverlapError(f"{key}: the platform declares no weight_bits, so a core's weights have no size")
    slots, bits = platform.get("batch_pipeline_slots"), int(platform["weight_bits"])
    buffer = platform.get("carry_buffer_bytes")
    return OverlapBudget(
        write_bytes=write, transfer_bytes=transfer, runs=-(-int(batch) // int(slots or 1)),
        cores=sum(int(ct.get("count", 1)) for ct in cores), row_bytes=max(1, -(-int(cores[0]["max_neurons"]) * bits // 8)),
        weight_bits=bits, value_bits=None if platform.get("activation_bits") is None else int(platform["activation_bits"]),
        buffer_bytes=None if buffer is None else int(buffer))
