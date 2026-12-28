"""What a candidate's quantities read: the layout and NoC views and the run's declarations and censuses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Tuple
from mimarsinan.deployment_record.quantities.spec import QuantityValue


class _NocEstimateView(Protocol):
    """The modeled NoC census a candidate's fragments price to (duck-typed;
    produced by the SANA-FE estimator, which this package must not import)."""

    @property
    def total_packets(self) -> float: ...
    @property
    def inter_tile_packets(self) -> float: ...
    @property
    def intra_tile_packets(self) -> float: ...
    @property
    def total_hops(self) -> float: ...


class _LayoutStatsView(Protocol):
    """The packing facts a candidate layout answers.

    Read-only properties, so any object exposing them satisfies it — including the
    objectives layer's own layout protocol, which this package must not import
    (quantities sits below it).
    """

    @property
    def total_hw_cores(self) -> int: ...
    @property
    def schedule_pass_count(self) -> int: ...
    @property
    def schedule_sync_count(self) -> int: ...
    @property
    def neural_segment_count(self) -> int: ...


@dataclass(frozen=True)
class CandidateQuantityContext:
    """Run declarations and censuses the layout itself does not carry.

    Every field is optional: an absent declaration keeps its quantities absent, so a
    candidate never claims a number nobody produced. The host/onchip censuses are
    filled by the search's layout hook (C3 wires the flow census); ``activity_factor``
    is the operator's declared switching-activity assumption.
    """

    timesteps: Optional[int] = None
    #: [U-LIF2 W12] The cycles a neuron runs per window (``stage_timesteps.neuron_cycles_per_window``); None reads S.
    neuron_cycles_per_window: Optional[int] = None
    #: [E1] Σ over the program's EXECUTION stages of their executed windows,
    #: computed upstream through ``chip_simulation.stage_timesteps`` — the same
    #: rule the runner sizes its simulation with. ``None`` when the candidate
    #: cannot determine the stage structure, which makes every latency-bearing
    #: axis refuse BY NAME instead of pricing a wall that is 3.75x short (the
    #: measured error of the retired ``timesteps x neural_segment_count``).
    latency_steps: Optional[int] = None
    #: [E2] The programming census of the candidate's pass structure, computed
    #: upstream under the DEPLOYED residency law: cores over every pass (core
    #: init is paid whether or not weights stayed), and cores/bytes over the
    #: passes that actually install weights. Absent without a pass structure,
    #: so the programming terms refuse instead of pricing zero.
    segment_cores: Optional[int] = None
    #: [U-N] The allocated physical cores over every pass (the census's per-pass cores summed): a wavefront head's
    #: dark cores are allocated (loaded) but not initialized, so this is the record's ``cores_allocated`` and may
    #: exceed ``segment_cores``.
    cores_allocated: Optional[int] = None
    #: [R1] The as-mapped committed cells of the planned program — the
    #: catalog's ``macs``/``cells_used`` at candidate completeness, and the
    #: event model's multiplicand (replicas really fire).
    cells_committed: Optional[int] = None
    reprogrammed_cores: Optional[int] = None
    reprogrammed_bytes: Optional[int] = None
    reprogram_passes: Optional[int] = None
    #: [H2] The planned pass structure's carry census under the run's sealed
    #: transfer discipline. Absent without the wire census, the discipline,
    #: or any crossing wire — absence means what the record's absence means.
    carried_raster_bytes: Optional[int] = None
    carry_peak_live_bytes: Optional[int] = None
    carry_out_bytes: Optional[int] = None
    carry_in_bytes: Optional[int] = None
    #: [U-F4] The carried bytes a declared on-chip carry buffer holds, and why the program does not fit it.
    carry_onchip_bytes: Optional[int] = None
    carry_onchip_refusal: Optional[str] = None
    #: A value-domain program's peak live values beside a declared buffer (``planes.live_carry``), else None.
    live_values: Optional[Tuple[Optional[int], str]] = None
    #: [U-F4] The declared on-chip carry buffer's capacity (``carry_buffer_bytes``), which its leakage and area price.
    carry_buffer_capacity_bytes: Optional[int] = None
    activity_factor: Optional[float] = None
    weight_bits: Optional[int] = None
    tiles: Optional[int] = None
    cores_per_tile: Optional[int] = None
    tile_mesh_height: Optional[int] = None
    cores_physical: Optional[int] = None
    neurons_physical: Optional[int] = None
    axons_physical: Optional[int] = None
    host_macs: Optional[int] = None
    onchip_macs: Optional[int] = None
    host_params: Optional[int] = None
    onchip_params: Optional[int] = None
    #: [R2] Host ComputeOp invocations of the flow — the per-invocation
    #: overhead multiplicand; from the same walk as the host MAC census.
    compute_op_count: Optional[int] = None
    #: The value-domain rule's event census (every committed cell computes once
    #: per inference): ``synaptic_events`` as a static fact, never the activity model.
    mac_events: Optional[int] = None
    #: The value grid of a value-domain run (``activation_bits``), for the value NoC bytes.
    value_bits: Optional[int] = None
    #: The value rule's answers (``value_domain.ValueDomainFacts``) when the run names the value
    #: domain, else None; its ``withheld`` pairs name the quantities the candidate cannot size, so
    #: the terms that multiply them are named unpriced (``Quantities(withheld=)``).
    value_rule: Optional[Any] = None
    #: The declared core types (``validity.CoreGeometry``), for the aggregates' validity.
    core_geometry: Optional[Any] = None
    #: The write law's inputs (``write_law.PlaneWrites``), present only when
    #: ``inference_batch_K`` is declared.
    writes: Optional[Any] = None
    #: [W08] The lane block of a chip declaring ``onchip_arithmetic`` (``lanes.lane_block_quantities``): the lane
    #: work estimated from the lane plan and lanes per tile, and the quantities withheld by name; empty otherwise.
    lane_quantities: Tuple[Tuple[str, QuantityValue], ...] = ()
    lane_withheld: Tuple[Tuple[str, str], ...] = ()
    #: [U-J] The host-chip boundary's quantities and withheld reasons (``objectives.host_link``): empty unless the
    #: resolved physics prices the host-chip link (an edge host block).
    host_link_quantities: Tuple[Tuple[str, QuantityValue], ...] = ()
    host_link_withheld: Tuple[Tuple[str, str], ...] = ()
    #: [W08] The candidate's output stage, printed beside its priced point (``output_stage_note``).
    output_stage: Optional[Mapping[str, Any]] = None
    #: [CL2] The ``(name, reason)`` pair of a target that declares no physics
    #: (``target_bundles.absolute_pricing_refusal``): the candidate's report carries it alone.
    pricing_refusal: Optional[Any] = None
    #: [targeted M2] Per (pass, segment) row, the synaptic events of its busiest physical core by the same model as
    #: ``synaptic_events`` (``compute_time.busiest_core_events``); formed only where the resolved physics prices
    #: compute per synaptic operation, None elsewhere (so no other chip's quantities change).
    pass_core_events: Optional[Tuple[float, ...]] = None
    #: The device cycles of the passes by the declared pass-time law (``declarations.device_cycles``), and why they are
    #: not stated; both None on every chip that declares none.
    device_cycles: Optional[float] = None
    device_cycles_withheld: Optional[str] = None
    #: [E-6] The MAC events per core type (``compute_technology.compute_split``), present only when a core type names
    #: a compute physics: each type's MAC energy at its own e_mac.
    compute: Optional[Any] = None
    #: [E-5] The run's converter resolution (``readout_law.adc_bits``), None when undeclared.
    readout_bits: Optional[int] = None
    #: [U-PP P-1] The schedule census of the pass structure that supplies ``latency_steps`` (the fragments'
    #: ``schedule_census``, through the programming census); None without one, and the layout statistics answer.
    pass_count: Optional[int] = None
    sync_count: Optional[int] = None
    #: [U-ENERGY class 3] Outputs (used columns) and used rows per evaluation over the evaluated cores.
    output_neurons: Optional[int] = None
    local_mem_read_elements: Optional[int] = None
    #: [U-ENERGY] The plane's two load censuses (``planes.loads.LoadInputs``) for the one load law.
    loads: Optional[Any] = None
    #: [thru:w3] Under the batch pipeline: the runs one inference costs (``batch_rounds.rounds_per_inference``), every
    #: count per run read per inference by them, and an input's span (``batch_rounds.input_span``) with what it
    #: withholds. None and empty without it.
    batch_rounds: Optional[Any] = None
    batch_slots: Optional[int] = None
    input_span: Tuple[Tuple[str, QuantityValue], ...] = ()
    input_span_withheld: Tuple[Tuple[str, str], ...] = ()
