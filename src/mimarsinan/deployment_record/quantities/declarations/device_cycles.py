"""The device cycles of a program's passes on a chip driven as on the FPGA card, by the measured pass-time law.

The law (``chip_simulation.odin_hacc.pass_time_law``) is exact on the events a pass delivers and emits. A candidate
counts no event, so the estimate models them from the declared activity factor: per core and pass, its used rows and
used neurons, each firing that share of the window's steps. The rest of a pass is counted: its time steps, its CLEAR
and its barrier per step. The cores of one sequencer take turns, so the cycles add over cores and passes.

- The published core clears three state bytes per used neuron, takes one time reference per step and waits per step
  for the export's drain bound (``drain_bound_cycles``, here at one event per used row and one spike per neuron).
- A generated core clears every neuron and waits the settling margin per step."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Optional, Tuple

from mimarsinan.chip_simulation.odin_hacc.pass_time_law import (
    LAWS, PassTimeLaw, generated_core_clear_writes, generated_core_law, published_core_clear_writes)
from mimarsinan.chip_simulation.odin_rtl.gen_cosim import SETTLE_CYCLES
from mimarsinan.deployment_record.platform_physics.constants import PhysicsConstantValue
from mimarsinan.deployment_record.platform_physics.pass_time import (
    DEVICE_CYCLE, PUBLISHED, PassTimeDeclaration, PassTimeError)
from mimarsinan.deployment_record.platform_physics.profile import PlatformPhysics
from mimarsinan.mapping.export.odin.program import drain_bound_cycles

CORE_PROGRAM = "t_core_program"
#: The rows ``at_declared_core`` states or leaves undeclared.
PROGRAM_KEYS = (CORE_PROGRAM,)
PUBLISHED_CHIP, PUBLISHED_GEOMETRY = "odin_stock_256x256", (256, 256)


def law_of(declared: PassTimeDeclaration, axons: int, neurons: int, weight_bits: int) -> PassTimeLaw:
    """The declared core's law at the chip's core geometry."""
    if declared.core != PUBLISHED:
        return generated_core_law(axons, neurons, weight_bits)
    if (axons, neurons) != PUBLISHED_GEOMETRY:
        raise PassTimeError(f"the published core's pass-time law holds at {PUBLISHED_GEOMETRY[0]} x "
                            f"{PUBLISHED_GEOMETRY[1]}, and the chip declares {axons} x {neurons}: declare a "
                            f"generated core")
    return LAWS[PUBLISHED_CHIP]


def core_pass_cycles(declared: PassTimeDeclaration, geometry: Tuple[int, int, int], *, rows: int, used_neurons: int,
                     steps: int, input_events: float, output_spikes: float) -> float:
    """One core's pass of ``steps`` time steps that receives ``input_events`` spikes and emits ``output_spikes``."""
    law = law_of(declared, *geometry)
    published = declared.core == PUBLISHED
    references = steps if published else 0
    clear = published_core_clear_writes(used_neurons) if published else generated_core_clear_writes(geometry[1])
    barrier = drain_bound_cycles(injected_events=rows, emitted_spike_bound=used_neurons) if published else SETTLE_CYCLES
    fixed = law.cycles(input_events=references, output_spikes=0, clear_writes=clear, barrier_cycles=steps * barrier,
                       time_steps=steps)
    return fixed + input_events * (law.sweep_cycles + law.per_input_event) + output_spikes * law.per_output_spike


def modeled_device_cycles(passes: Any, platform: Mapping[str, Any], declared: PassTimeDeclaration, *,
                          window: Optional[int], activity: Optional[float]) -> Tuple[Optional[float], str]:
    """(the device cycles of one inference's passes, or None with why the plane does not state them)."""
    if window is None or activity is None:
        return None, "the pass-time law counts events, which a candidate models from a declared activity_factor"
    kinds = {(int(ct["max_axons"]), int(ct["max_neurons"])) for ct in platform.get("cores") or ()}
    bits = platform.get("weight_bits")
    if len(kinds) != 1 or bits is None:
        return None, f"the pass-time law holds for one declared core type of a stated weight width, got {sorted(kinds)}"
    if any(row.core_extents is None or row.compute_steps is None for row in passes.rows):
        return None, "a pass states no used rows and columns per core, or no time steps"
    geometry, share = (*next(iter(kinds)), int(bits)), float(window) * float(activity)
    return sum(core_pass_cycles(declared, geometry, rows=rows, used_neurons=columns, steps=int(row.compute_steps),
                                input_events=share * rows, output_spikes=share * columns)
               for row in passes.rows for rows, columns in row.core_extents), ""


def _program_wall(quantities: Any, physics: PlatformPhysics, declared: PassTimeDeclaration) -> PhysicsConstantValue:
    cores, axons, neurons, bits = (quantities.get(key).value for key in (
        "cores_physical", "axons_physical", "neurons_physical", "weight_bits"))
    law, cycle = law_of(declared, int(axons / cores), int(neurons / cores), int(bits)), physics.constants[DEVICE_CYCLE]
    return PhysicsConstantValue(
        key=CORE_PROGRAM, low=cycle.low * law.program_stream, nominal=cycle.nominal * law.program_stream,
        high=cycle.high * law.program_stream, unit=cycle.unit, evidence_kind="derived", citation=declared.citation,
        derivation=f"{law.program_stream} device cycles to stream one core's program x {DEVICE_CYCLE}")


def at_declared_core(quantities: Any, physics: PlatformPhysics) -> PlatformPhysics:
    """``physics`` with the wall of streaming one core's program by the declared law, in place of the description's own;
    a wall the run states itself stands. A view that states no device cycles (several core types, a sealed record)
    places the law at no core, so the wall is left undeclared and refuses by name. Itself without the declaration."""
    declared = physics.pass_time_law
    if declared is None or (physics.has(CORE_PROGRAM) and physics.constants[CORE_PROGRAM].overridden):
        return physics
    rows = {key: value for key, value in physics.constants.items() if key not in PROGRAM_KEYS}
    if physics.has(DEVICE_CYCLE) and quantities.has("device_cycles"):
        rows[CORE_PROGRAM] = _program_wall(quantities, physics, declared)
    return replace(physics, constants=rows)
