"""SANA-FE's synchronized-TTFS chip readout against the TTFS contract at atol 0 (built SANA-FE; slow).

The chip opens a core's window at its dependency level (``stage_wiring.synchronized_windows``), so every producer's
window closes before its consumer's opens. The stored ``ChipLatency`` latency is no such order: the ALAP raise can give
a producer the latency of its consumer (skip: the stage-input reader is raised to latency 1, the latency of the core
that reads it). Grouping by it is the seeded fault the readout comparison has to catch."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
import torch

from integration.parity_harness import ensure_sanafe
from mimarsinan.chip_simulation.sanafe.net_synth import build
from mimarsinan.mapping.packing.hybrid_build_pool import build_identity_hybrid_mapping
from mimarsinan.mapping.packing.pass_timing import executed_core_latencies
from unit.mapping.residency.executed import vehicles as V


def _raised_input_readers(mapping) -> int:
    count = 0
    for stage in V.neural_passes(mapping):
        hcm = stage.hard_core_mapping
        for core, lat in zip(hcm.cores, executed_core_latencies(hcm)):
            count += lat > 0 and any(getattr(s, "is_input_", False) and not getattr(s, "is_off_", False)
                                     and not getattr(s, "is_always_on_", False) for s in core.axon_sources)
    return count


def _identity_program(kind):
    repr_ = V.chain_repr(seed=0) if kind == "chain" else V.branchy_repr(kind)
    return build_identity_hybrid_mapping(ir_graph=V.ir_of(repr_))


def _differing_readouts(identity) -> int:
    from mimarsinan.chip_simulation.behavior_config import NeuralBehaviorConfig
    from mimarsinan.chip_simulation.sanafe.runner import SanafeRunner
    from mimarsinan.chip_simulation.ttfs.ttfs_executor import run_ttfs_hybrid_contract
    from mimarsinan.chip_simulation.ttfs.ttfs_recorder import compare_ttfs_records

    behavior = NeuralBehaviorConfig(spiking_mode="ttfs_cycle_based", firing_mode="TTFS", thresholding_mode="<=",
                                    spike_generation_mode="TTFS")
    runner = SanafeRunner(mapping=identity, simulation_length=V.T, behavior=behavior,
                          ttfs_cycle_schedule="synchronized", pass_transfer="collapse")
    compared = differing = 0
    for b in range(3):
        x = torch.rand(1, V.IN, generator=torch.Generator().manual_seed(b)).numpy().astype(np.float64)
        with contextlib.redirect_stdout(io.StringIO()):
            ref = run_ttfs_hybrid_contract(identity, x, simulation_length=V.T, spiking_mode="ttfs_cycle_based",
                                           ttfs_cycle_schedule="synchronized").record
            rec = runner.run(x, sample_index=0)
        hardware = rec.to_ttfs_hardware_subset(spiking_mode="ttfs_cycle_based")
        differing += len(compare_ttfs_records(ref, hardware, atol=0.0, rtol=0.0))
        compared += sum(len(seg.cores) for seg in hardware.segments.values())
    assert compared > 0
    return differing


@pytest.mark.slow
@pytest.mark.timeout(900)
@pytest.mark.parametrize("kind", ["skew3", "skip", "shift_probe", "chain"])
def test_the_synchronized_ttfs_readout_equals_the_contract(kind):
    ensure_sanafe()
    identity = _identity_program(kind)
    assert (_raised_input_readers(identity) > 0) == (kind != "chain")
    assert _differing_readouts(identity) == 0


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_windows_by_stored_latency_are_caught(monkeypatch):
    def by_latency(segment):
        latencies = [int(core.latency) for core in segment.cores]
        return max(latencies) + 1, latencies

    ensure_sanafe()
    monkeypatch.setattr(build, "synchronized_windows", by_latency)
    assert _differing_readouts(_identity_program("skip")) > 0
