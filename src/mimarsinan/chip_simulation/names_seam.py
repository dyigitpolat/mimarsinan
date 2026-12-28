"""The seam by which a run on source names enters the reference executors (``certification/program_check/source_run``).

An executor moves values and hands them to kernels. An armed ``NamesRun`` stands in for the kernels only: each executor
asks for it after its own gather, in the branch a deployment runs, and hands it what it would hand the kernel, so a name
reaches a core through the executor's own store, assemble and gather code. None, the default, changes no executor."""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Iterator, Optional, Protocol

import torch

__all__ = ["NamesRun", "armed_names_run", "names_run_armed"]


class NamesRun(Protocol):
    """What stands in for the declared kernels while an executor runs on source names."""

    def begin_run(self, x: torch.Tensor) -> None:
        """One run of the program (one input slot's rows) starts on the raw input ``x`` ``(rows, width)``."""
        ...

    def begin_stage(self, stage: Any) -> None:
        """The executor starts an executed unit."""
        ...

    def value_kernel(self, core: int, signal: torch.Tensor, law: Any, weight: Optional[torch.Tensor]) -> torch.Tensor:
        """In place of ``run_core_law`` on core ``core`` of the unit."""
        ...

    def entry_transform(self, core: int, transform: Any) -> Any:
        """In place of the entry snap ``transform`` (None: the core has none) of a core's input columns."""
        ...

    def payload(self, block: torch.Tensor, binding: Any) -> torch.Tensor:
        """In place of a bound bank's payload codes: ``block`` is its write's values as the executor laid them out."""
        ...

    def host_kernel(self, op: Any, gathered: torch.Tensor) -> torch.Tensor:
        """In place of a host op's kernel on its gathered input."""
        ...

    def host_train(self, op: Any, value: torch.Tensor, window: int) -> torch.Tensor:
        """In place of the spike train a host op's boundary publishes, ``(window, rows, width)``."""
        ...

    def entry_rates(self, stage: Any, rates: torch.Tensor) -> torch.Tensor:
        """A stage's input in the wire domain, before the clamp and the encode."""
        ...

    def encode(self, rates: torch.Tensor, window: int, channels: Optional[torch.Tensor]) -> torch.Tensor:
        """In place of the encode of clamped rates, ``(window, rows, width)``."""
        ...

    def neuron_policy(self, flow: Any, seg: dict, policy: Any) -> Any:
        """In place of the per-cycle neuron policy of the unit's cores."""
        ...

    def event_update(self, update: Any) -> Any:
        """In place of the operations ``update`` (``models/spiking/serial/event_update``) of one step of a per-event
        core, called by the fold itself."""
        ...

    def core_reads(self, bucket: Any, reads: torch.Tensor) -> None:
        """What a bucket of cores ``(rows, cores, axons)`` received this cycle, after the gather."""
        ...


_ARMED: "contextvars.ContextVar[Optional[NamesRun]]" = contextvars.ContextVar("names_run", default=None)


def armed_names_run() -> Optional[NamesRun]:
    """The armed run on source names, None in every other run."""
    return _ARMED.get()


@contextlib.contextmanager
def names_run_armed(run: NamesRun) -> Iterator[None]:
    """Every reference executor started inside the block runs on source names."""
    token = _ARMED.set(run)
    try:
        yield
    finally:
        _ARMED.reset(token)
