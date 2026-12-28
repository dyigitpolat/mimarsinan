"""What a carried wire weighs: the bytes it is buffered in, the bytes it moves, and the most that is live at once."""

from __future__ import annotations

from itertools import accumulate
from typing import Iterable, Tuple

from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE, TRANSFER_DISCIPLINES, VERBATIM, raster_bytes


def carried_wire_bytes(width: int, timesteps: int, transfer: str) -> int:
    """Bytes one carried wire occupies under ``transfer`` — the cost of the choice.

    VERBATIM buffers one bit per (neuron, cycle); COLLAPSE buffers a window count,
    which fits in ``log2(T + 1)`` bits. That ratio IS the trade between the two
    disciplines, and it is why both exist rather than one being an error.
    """
    if transfer == VERBATIM:
        return raster_bytes(width, timesteps)
    if transfer != COLLAPSE:
        raise ValueError(f"unknown pass transfer {transfer!r}; "
                         f"expected one of {TRANSFER_DISCIPLINES}")
    return int(width) * ((max(int(timesteps), 1).bit_length() + 7) // 8)


def boundary_transfer_bytes(*, width: int, timesteps: int) -> int:
    """Bytes ONE carried wire moves across the chip boundary, per direction.

    Dense under BOTH disciplines, and that is a fact of the runner rather than
    a modelling choice: what leaves the chip is the window's emissions (both
    disciplines read the same spike trace; COLLAPSE's reduction to window
    counts happens host-side afterwards), and what re-enters is a spike train,
    because the chip's input interface takes trains and nothing else.

    So the discipline chooses what the HOST BUFFERS between the two passes
    (:func:`carried_wire_bytes`), not what crossed — under COLLAPSE the
    transfer is strictly larger than the buffer. Dense is also an upper bound
    on an address-event link, where the cost would follow the emitted spikes;
    pricing that needs a declared per-event width nobody declares yet.
    """
    return raster_bytes(int(width), int(timesteps))


def peak_live(held: Iterable[Tuple[int, int, int]], boundary_count: int) -> int:
    """The most that ``(size, start, end)`` spans hold at once over ``boundary_count`` pass boundaries: a span is live
    over the boundaries ``start`` to ``end - 1``. One sweep, whatever the number of spans."""
    change = [0] * (boundary_count + 1)
    for size, start, end in held:
        if start < min(end, boundary_count):
            change[start] += size
            change[min(end, boundary_count)] -= size
    return max(accumulate(change[:-1]), default=0)
