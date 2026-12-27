"""Every cycle-atomic theorem the ODIN point denies refuses BY NAME.

A mechanism whose correctness argument assumes one compare per cycle, or a
lossless unbounded accumulator, is not "approximate" under the point — it is
wrong, and running it would publish a different physics as the deployed
number. Each of these is a typed error naming the axis that refused it.
"""

from __future__ import annotations

import copy

import pytest
import torch

from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.models.spiking.hybrid.flow import SpikingHybridCoreFlow
from mimarsinan.models.spiking.serial import (
    CycleAtomicRefusalError,
    MappingTransformRefusalError,
    SaturatingMembraneRefusalError,
    SerialMembraneInitError,
)

from .test_serial_executors import (
    PER_EVENT_LAW,
    PER_EVENT_UNBOUNDED,
    T,
    build_chain,
    build_flow,
)

_SATURATING_PER_CYCLE = SomaLaw(
    firing_mode="Novena", thresholding_mode="<=",
    firing_granularity="per_cycle",
    membrane_arithmetic="saturating_unsigned", membrane_bits=8,
)


def _sample():
    torch.manual_seed(3)
    return torch.rand(2, 8) * 0.9


@pytest.mark.parametrize("closed_form,named", [(False, "gated integrate-then-emit executor"),
                                                (True, "synchronized count executor")])
def test_the_synchronized_count_executor_refuses_per_event(closed_form, named):
    """[U-LIF2 W9] Integrate then emit's executor of record (the gated cycle-level executor) and its closed form,
    reached by its name, each refuse by its own name."""
    _, hybrid = build_chain()
    flow = build_flow(hybrid, law=PER_EVENT_UNBOUNDED, packed=True)
    flow.lif_execution_synchronized = True
    flow.window_count_closed_form = closed_form
    with pytest.raises(CycleAtomicRefusalError, match=named):
        with torch.no_grad():
            flow(_sample())


@pytest.mark.parametrize("closed_form,named", [(False, "gated integrate-then-emit executor.*clamps"),
                                                (True, "linear accumulator")])
def test_the_synchronized_count_executor_refuses_a_saturating_membrane(closed_form, named):
    _, hybrid = build_chain()
    flow = build_flow(hybrid, law=_SATURATING_PER_CYCLE, packed=True)
    flow.lif_execution_synchronized = True
    flow.window_count_closed_form = closed_form
    with pytest.raises(SaturatingMembraneRefusalError, match=named):
        with torch.no_grad():
            flow(_sample())


def test_per_hop_retimed_level_stages_refuse_per_event():
    _, hybrid = build_chain(retimed_levels=True)
    assert any(
        getattr(stage, "retimed_level_stages", None) for stage in hybrid.stages
    ), "fixture must actually carry retimed level stages"
    with pytest.raises(CycleAtomicRefusalError, match="retimed level stages"):
        build_flow(hybrid, law=PER_EVENT_UNBOUNDED, packed=True)


def test_membrane_readout_decode_refuses_a_saturating_membrane():
    _, hybrid = build_chain()
    with pytest.raises(SaturatingMembraneRefusalError, match="Q_T"):
        SpikingHybridCoreFlow(
            (8,), hybrid, T,
            firing_mode="Novena", spike_mode="Uniform", thresholding_mode="<=",
            spiking_mode="lif", cycle_accurate_lif_forward=True,
            membrane_readout=True, soma_law=PER_EVENT_LAW,
        )


def test_an_output_tile_of_a_neuron_split_passes_the_executor_seam():
    """A neuron-split fragment carries every axon and a disjoint neuron slice: output tiling, fold-invariant."""
    _, hybrid = build_chain()
    mutated = copy.deepcopy(hybrid)
    stage = next(s for s in mutated.stages if s.hard_core_mapping is not None)
    stage.hard_core_mapping.soft_core_placements_per_hard_core[0][0][
        "split_group_id"] = 7
    build_flow(mutated, law=PER_EVENT_UNBOUNDED, packed=True)


@pytest.mark.parametrize("field", ["psum_role", "coalescing_group_id"])
def test_a_fan_in_fragment_is_refused_at_the_executor_seam(field):
    _, hybrid = build_chain()
    mutated = copy.deepcopy(hybrid)
    stage = next(s for s in mutated.stages if s.hard_core_mapping is not None)
    stage.hard_core_mapping.soft_core_placements_per_hard_core[0][0][field] = 1
    with pytest.raises(MappingTransformRefusalError, match="fan-in splitting"):
        build_flow(mutated, law=PER_EVENT_UNBOUNDED, packed=True)


def test_a_fused_fan_in_is_refused_at_the_executor_seam():
    """A wide layer's core over several physical cores, whose placement names no coalescing group (a shared bank)."""
    _, hybrid = build_chain()
    mutated = copy.deepcopy(hybrid)
    stage = next(s for s in mutated.stages if s.hard_core_mapping is not None)
    core = stage.hard_core_mapping.cores[0]
    core.fused_component_axons = [core.axons_per_core // 2, core.axons_per_core // 2]
    with pytest.raises(MappingTransformRefusalError, match="fuses 2 physical cores"):
        build_flow(mutated, law=PER_EVENT_UNBOUNDED, packed=True)


def test_core_coalescing_is_refused_at_the_executor_seam():
    _, hybrid = build_chain()
    mutated = copy.deepcopy(hybrid)
    stage = next(s for s in mutated.stages if s.hard_core_mapping is not None)
    placements = stage.hard_core_mapping.soft_core_placements_per_hard_core[0]
    placements.append(dict(placements[0]))
    with pytest.raises(MappingTransformRefusalError, match="coalescing"):
        build_flow(mutated, law=PER_EVENT_UNBOUNDED, packed=True)


def test_a_non_integral_window_start_membrane_is_refused():
    _, hybrid = build_chain()
    with pytest.raises(SerialMembraneInitError, match="NOT an integer"):
        build_flow(hybrid, law=PER_EVENT_UNBOUNDED, packed=True,
                   membrane_init=0.25)


@pytest.mark.parametrize("membrane_init", [1.0, 2.0, -1.0])
def test_a_window_start_membrane_outside_zero_to_theta_is_refused(membrane_init):
    """The OTHER half of §1.2, and the half the row-pair lemma needs: at
    ``V0*theta >= theta`` the zero-magnitude row of every pair fires on entry,
    so the deployed count depends on which rows are masked. Integrality alone
    admits every one of these — each V0*theta below is a whole number."""
    _, hybrid = build_chain()
    charges = {
        float(membrane_init) * float(core.threshold)
        for stage in hybrid.stages if stage.hard_core_mapping is not None
        for core in stage.hard_core_mapping.cores
    }
    assert charges and all(c == round(c) for c in charges), (
        f"the integrality half must not be what refuses these: {charges}")
    with pytest.raises(SerialMembraneInitError, match=r"\[0, theta\)"):
        build_flow(hybrid, law=PER_EVENT_UNBOUNDED, packed=True,
                   membrane_init=membrane_init)


def test_a_half_window_start_on_an_even_theta_is_admitted():
    """V0=0.5 with an even theta is integral AND inside the window, so both
    halves pass and the flow builds."""
    _, hybrid = build_chain()
    for stage in hybrid.stages:
        if stage.hard_core_mapping is None:
            continue
        for core in stage.hard_core_mapping.cores:
            core.threshold = 4.0
    build_flow(hybrid, law=PER_EVENT_UNBOUNDED, packed=True, membrane_init=0.5)


def test_the_default_point_admits_every_one_of_these():
    """The refusals are POINT-keyed: nothing above fires at the default law."""
    _, hybrid = build_chain()
    _, retimed = build_chain(retimed_levels=True)
    build_flow(retimed, law=SomaLaw.resolve({}), packed=True)
    flow = build_flow(hybrid, law=SomaLaw.resolve({}), packed=True,
                      membrane_init=0.25)
    flow.lif_execution_synchronized = True
    with torch.no_grad():
        flow(_sample())
    SpikingHybridCoreFlow(
        (8,), hybrid, T,
        firing_mode="Default", spike_mode="Uniform", thresholding_mode="<",
        spiking_mode="lif", cycle_accurate_lif_forward=True,
        membrane_readout=True,
    )
