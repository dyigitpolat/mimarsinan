"""The two roundings of a segment input to a spike count, and a census of the values on which they differ.

The deployed host turns a value ``rate`` into ``rate * T`` spikes by the chip's rule (``spike_modes.comb_spike_count``):
the product in 64 bits, a half away from zero. The training walk of a synchronized LIF network that integrates before it
emits rounds the product in the tensor's own precision, 32 bits, and a half to even (``RoundedStaircaseFunction``). The
two counts differ by one exactly on a value whose product is a half count up to the last bit of a 32-bit number: 2.5
stays 2 in training and becomes 3 on the host. Counts on the cores behind such an input may then differ too. With equal
segment inputs every neuron emits the same count. The walks that carry spike trains (streamed LIF, a hop that fires while
it integrates) encode by the host's rule already."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional

import torch

from mimarsinan.chip_simulation.recording.spike_modes import comb_spike_count


def rounds_apart(rates: torch.Tensor, T: int) -> torch.Tensor:
    """Per value of ``rates`` in [0, 1], whether the host's count and the training framework's differ."""
    return torch.round(rates * T).to(torch.long) != comb_spike_count(rates, T)


@dataclass
class RoundingCensus:
    """The values a training walk rounded to a count, and those among them that the host rounds to another one."""

    values: int = 0
    apart: int = 0

    def line(self) -> str:
        return (f"host rounding: {self.apart} of {self.values} values rounded to a spike count take another count on "
                f"the host (the product in 64 bits, a half away from zero) than in the training framework (in 32 bits, "
                f"a half to even)")


_CENSUS: ContextVar[Optional[RoundingCensus]] = ContextVar("host_rounding_census", default=None)


@contextmanager
def rounding_census() -> Iterator[RoundingCensus]:
    """Count, for the scope, every value that a training walk rounds to a count (``note_rounding``)."""
    census = RoundingCensus()
    token = _CENSUS.set(census)
    try:
        yield census
    finally:
        _CENSUS.reset(token)


def note_rounding(rates: torch.Tensor, T: int) -> None:
    """Add ``rates`` to the open census (nothing outside one: training rounds without it)."""
    census = _CENSUS.get()
    if census is not None:
        census.values += int(rates.numel())
        census.apart += int(rounds_apart(rates.detach(), T).sum())
