"""The synchronized windows of a built pass follow its producer order, whatever its stored latencies say."""

from __future__ import annotations

from types import SimpleNamespace

from mimarsinan.chip_simulation.stage_wiring import synchronized_windows
from mimarsinan.code_generation.cpp_chip_model import SpikeSource


def _segment(reads, latencies):
    """Cores reading the given cores (a stage input where a core reads none), with the given stored latencies."""
    cores = []
    for sources, latency in zip(reads, latencies):
        axons = [SpikeSource(p, 0) for p in sources] or [SpikeSource(-2, 0, is_input=True)]
        cores.append(SimpleNamespace(axon_sources=axons, latency=latency))
    return SimpleNamespace(cores=cores)


def test_a_producer_stored_at_its_consumers_latency_takes_an_earlier_window():
    # The ALAP raise of a skip connection: core 0 is raised to latency 1, the latency of core 1, which reads it.
    count, windows = synchronized_windows(_segment([[], [0], [0, 1]], [1, 1, 2]))
    assert (count, list(windows)) == (3, [0, 1, 2])


def test_the_windows_follow_the_reads_against_the_core_index():
    count, windows = synchronized_windows(_segment([[1], []], [0, 0]))
    assert (count, list(windows)) == (2, [1, 0])


def test_independent_cores_share_a_window():
    count, windows = synchronized_windows(_segment([[], [], [0, 1]], [0, 0, 1]))
    assert (count, list(windows)) == (2, [0, 0, 1])


def test_a_pass_without_cores_has_one_window():
    assert synchronized_windows(_segment([], []))[0] == 1
