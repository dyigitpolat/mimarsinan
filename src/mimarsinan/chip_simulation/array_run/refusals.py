"""What the array executor refuses by name."""

from __future__ import annotations

from mimarsinan.common.refusal import ToolchainRefusal


class ArrayProgramError(ToolchainRefusal, ValueError):
    """A program, or a reading of one, that the array executor does not run."""


class OffGridSumError(ToolchainRefusal, RuntimeError):
    """A sum of codes times weights beside the grid of the fixed-point weights: a fault of the device that computed it."""


class PlanComparisonError(ToolchainRefusal, ValueError):
    """Two plans whose outputs under write error are not comparable: their positions share written copies, or their
    conversions group inputs, in different ways."""
