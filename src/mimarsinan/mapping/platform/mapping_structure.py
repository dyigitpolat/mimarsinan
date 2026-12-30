"""Shared, stateless structural decision helpers for mapping backends (tiling mode, bias-axon counting)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Mapping, Optional, Tuple

from mimarsinan.mapping.platform.platform_constraints import resolve_platform_mapping_params
from mimarsinan.mapping.support.overlap import refuse_overlap
from mimarsinan.mapping.support.plan_declarations import (  # noqa: F401  (re-exported: the plan keys' refusals)
    BatchPipelineError as BatchPipelineError, PoolAdmissionError as PoolAdmissionError, PositionMultiplexingError,
    ResidencyPlanError, layer_copies_declaration, multiplexed_layers_declaration, one_load_serves_the_batch,
    products_between_barriers, refuse_batch_slots, refuse_kernel_sharing_on_signed_rows, refuse_layers_with_copies,
    refuse_wide_layer_split, residency_declaration, unshared_layers_join,
    refuse_batch_loads_beside_operands as refuse_batch_loads_beside_operands,
    refuse_slots_beside_operands as refuse_slots_beside_operands, wavefront_group_ends_declaration)
from mimarsinan.mapping.support.tiling_mode import (
    compute_core_input_count as compute_core_input_count,
    TilingMode as TilingMode,
    WideFanInUnsupportedError as WideFanInUnsupportedError,
    compute_fc_tiling_mode as compute_fc_tiling_mode,
)

#: Field metadata of a capability served only when declared, so an undeclared one leaves every dict unchanged.
DECLARED_ONLY = {"declared_only": True}
#: A declared-only capability the mapping walk reads: the pass planner takes the walk's cores and never the key.
WALK_ONLY = {**DECLARED_ONLY, "walk_only": True}
#: A declared-only capability that orders the batch over a planned program: the builder states it, no planner takes it.
ORDER_ONLY = {**DECLARED_ONLY, "order_only": True}


@dataclass(frozen=True)
class ChipCapabilities:
    """Declared chip permissions and core grid — the capability layer MappingStrategy derives per-layer decisions from.

    allow_per_layer_s is a RESERVED gate (default False ⇒ byte-identical; no mapping decision consults it yet).
    """

    max_axons: int | None = None
    max_neurons: int | None = None
    hardware_bias: bool = False
    allow_coalescing: bool = False
    allow_neuron_splitting: bool = False
    allow_scheduling: bool = False
    allow_per_layer_s: bool = False
    # The scheduled-build pass budget the planner's residency floor is sized
    # against; dropping it pins the answer to the default and disarms streaming.
    max_schedule_passes: int = 8
    # [E85] The executed residency step ({step, index}); None = U1's pass planner.
    residency_plan: Optional[Mapping[str, Any]] = field(default=None, hash=False, metadata=DECLARED_ONLY)
    # [W02] One copy of each shared bank serves its instances in turn; None = undeclared (one copy per instance).
    position_multiplexing: Optional[bool] = field(default=None, metadata=DECLARED_ONLY)
    # [U-F4] Under position multiplexing, levels share passes as a wavefront; None = undeclared (one level per pass).
    pipelined_multiplexing: Optional[bool] = field(default=None, metadata=DECLARED_ONLY)
    # Under position multiplexing, the perceptron indices whose banks share one copy; None = undeclared (every bank).
    multiplexed_layers: Optional[Tuple[int, ...]] = field(default=None, metadata=DECLARED_ONLY)
    # [thru:k] Under pipelined multiplexing, a wavefront group's free cores hold more copies of its banks; None =
    # undeclared (one copy per bank). The cores one copy of a group may take; None = undeclared (every declared core).
    layer_replication: Optional[bool] = field(default=None, metadata=DECLARED_ONLY)
    wavefront_group_cores: Optional[int] = field(default=None, metadata=DECLARED_ONLY)
    # [thru:w2] Under pipelined multiplexing, a run serves this many inputs, which share the wavefront groups' passes;
    # None = undeclared (one input per run). The inputs whose carried values the chip holds at once (the chip's
    # statement); None = unstated, so a declared batch_pipeline_slots is refused.
    batch_pipeline_slots: Optional[int] = field(default=None, metadata=DECLARED_ONLY)
    carry_input_slots: Optional[int] = field(default=None, metadata=DECLARED_ONLY)
    # [resident] Under layer replication, the copies' allocation and allotment ({allocation, copies, stationary}); None =
    # undeclared (each wavefront group's copies fill the chip alone, the owner's rule).
    layer_copies: Optional[Mapping[str, Any]] = field(default=None, hash=False, metadata=DECLARED_ONLY)
    # [partition] Under pipelined multiplexing, the program levels after which a wavefront group ends; None = undeclared
    # (a group ends where one copy of its banks no longer packs).
    wavefront_group_ends: Optional[Tuple[int, ...]] = field(default=None, metadata=DECLARED_ONLY)
    products_per_barrier: Optional[int] = field(default=None, metadata=DECLARED_ONLY)  # a core's, between barriers
    unshared_layers_share_passes: Optional[bool] = field(default=None, metadata=DECLARED_ONLY)  # they join the groups
    group_serves_batch: Optional[bool] = field(default=None, metadata=ORDER_ONLY)  # one load, then the next
    write_bytes_beside_pass: Optional[int] = field(default=None, metadata=ORDER_ONLY)  # weights, beside computation
    transfer_bytes_beside_pass: Optional[int] = field(default=None, metadata=ORDER_ONLY)  # carried values, likewise
    # A kernel no pass holds is cut along its outputs (``support/wide_layers.py``); None = undeclared (it is refused).
    split_wide_layers: Optional[bool] = field(default=None, metadata=WALK_ONLY)

    def __post_init__(self) -> None:
        if self.residency_plan is not None:
            residency_declaration(self.residency_plan)
        if self.residency_plan is not None and not self.allow_scheduling:
            raise ResidencyPlanError(
                "residency_plan is declared but allow_scheduling is not: a residency plan is a multi-pass "
                "schedule, so the chip must declare allow_scheduling")
        if self.position_multiplexing is not None and not isinstance(self.position_multiplexing, bool):
            raise PositionMultiplexingError(f"position_multiplexing must be a bool, got {self.position_multiplexing!r}")
        if self.position_multiplexing and (not self.allow_scheduling or self.residency_plan is not None):
            raise PositionMultiplexingError("position_multiplexing serves a bank's instances in turn over passes: it needs "
                                            "allow_scheduling and is not planned together with a residency_plan")
        if self.pipelined_multiplexing is not None and not isinstance(self.pipelined_multiplexing, bool):
            raise PositionMultiplexingError(f"pipelined_multiplexing must be a bool, got {self.pipelined_multiplexing!r}")
        if self.pipelined_multiplexing and not self.position_multiplexing:
            raise PositionMultiplexingError("pipelined_multiplexing shares passes between the levels position "
                                            "multiplexing serves: it needs position_multiplexing")
        if self.multiplexed_layers is not None:
            object.__setattr__(self, "multiplexed_layers", multiplexed_layers_declaration(self.multiplexed_layers))
            if not self.position_multiplexing:
                raise PositionMultiplexingError("multiplexed_layers selects the banks position multiplexing serves "
                                                "on one copy: it needs position_multiplexing")
        if self.layer_replication is not None and not isinstance(self.layer_replication, bool):
            raise PositionMultiplexingError(f"layer_replication must be a bool, got {self.layer_replication!r}")
        if self.layer_replication and not self.pipelined_multiplexing:
            raise PositionMultiplexingError("layer_replication copies the banks of pipelined multiplexing's wavefront "
                                            "groups: it needs pipelined_multiplexing")
        groups = self.wavefront_group_cores
        if groups is not None and (isinstance(groups, bool) or not isinstance(groups, int) or groups < 1):
            raise PositionMultiplexingError(f"wavefront_group_cores must be an integer >= 1, got {groups!r}")
        if groups is not None and not self.layer_replication:
            raise PositionMultiplexingError("wavefront_group_cores bounds the cores one copy of a wavefront group "
                                            "takes so that the rest hold copies: it needs layer_replication")
        refuse_batch_slots(self.batch_pipeline_slots, self.carry_input_slots, self.pipelined_multiplexing)
        refuse_layers_with_copies(self.multiplexed_layers, self.layer_replication, self.batch_pipeline_slots)
        if self.layer_copies is not None:
            layer_copies_declaration(self.layer_copies)
            if not self.layer_replication:
                raise PositionMultiplexingError("layer_copies allots the copies of layer_replication's wavefront "
                                                "groups: it needs layer_replication")
        if self.wavefront_group_ends is not None:
            object.__setattr__(self, "wavefront_group_ends",
                               wavefront_group_ends_declaration(self.wavefront_group_ends))
            if not self.pipelined_multiplexing or groups is not None:
                raise PositionMultiplexingError("wavefront_group_ends states where pipelined multiplexing's wavefront "
                                                "groups end: it needs pipelined_multiplexing, without the bound "
                                                "wavefront_group_cores")
        products_between_barriers(self.products_per_barrier, self.pipelined_multiplexing)
        unshared_layers_join(self.unshared_layers_share_passes, self.pipelined_multiplexing)
        one_load_serves_the_batch(self.group_serves_batch, self.pipelined_multiplexing, self.layer_copies)
        refuse_overlap(self.write_bytes_beside_pass, self.transfer_bytes_beside_pass,
                       products_per_barrier=self.products_per_barrier, group_serves_batch=self.group_serves_batch,
                       layer_copies=self.layer_copies)
        refuse_wide_layer_split(self.split_wide_layers, self.allow_scheduling)

    @classmethod
    def from_platform_constraints(
        cls, constraints: Mapping[str, Any]
    ) -> "ChipCapabilities":
        """Read the WHOLE declaration from a platform-constraints / wizard body dict.

        The permission/scheduling flags come off the dict directly; the geometry (``max_axons``/``max_neurons``/
        ``hardware_bias``) is resolved from the declared core grid — ``cores`` (a resolved platform) or ``core_types``
        (a wizard body) — by :func:`resolve_platform_mapping_params`, the SAME SSOT the layout mapper is configured
        from: the EFFECTIVE per-core limits the tiling decision consumes (the grid maximum, minus the bias axon when the
        cores carry no hardware bias). A dict declaring no core grid leaves them at their "not declared" defaults
        (``None``/``False``) rather than inventing a chip.
        """
        cores = constraints.get("cores") or constraints.get("core_types") or ()
        allow_coalescing = bool(constraints.get("allow_coalescing", False))
        refuse_kernel_sharing_on_signed_rows(constraints.get("position_multiplexing"), cores)
        geometry = resolve_platform_mapping_params(list(cores), allow_coalescing=allow_coalescing) if cores else None
        return cls(
            max_axons=None if geometry is None else geometry.effective_max_axons,
            max_neurons=None if geometry is None else geometry.effective_max_neurons,
            hardware_bias=False if geometry is None else geometry.hardware_bias,
            allow_coalescing=allow_coalescing,
            allow_neuron_splitting=bool(constraints.get("allow_neuron_splitting", False)),
            allow_scheduling=bool(constraints.get("allow_scheduling", False)),
            allow_per_layer_s=bool(constraints.get("allow_per_layer_s", False)),
            max_schedule_passes=int(constraints.get("max_schedule_passes", 8) or 8),
            residency_plan=(
                None if constraints.get("residency_plan") is None
                else _declared_residency_plan(constraints["residency_plan"])
            ),
            position_multiplexing=constraints.get("position_multiplexing"),
            pipelined_multiplexing=constraints.get("pipelined_multiplexing"),
            multiplexed_layers=constraints.get("multiplexed_layers"),
            layer_replication=constraints.get("layer_replication"),
            wavefront_group_cores=constraints.get("wavefront_group_cores"),
            batch_pipeline_slots=constraints.get("batch_pipeline_slots"),
            carry_input_slots=constraints.get("carry_input_slots"),
            layer_copies=constraints.get("layer_copies"),
            wavefront_group_ends=constraints.get("wavefront_group_ends"),
            products_per_barrier=constraints.get("products_per_barrier"),
            unshared_layers_share_passes=constraints.get("unshared_layers_share_passes"),
            group_serves_batch=constraints.get("group_serves_batch"),
            write_bytes_beside_pass=constraints.get("write_bytes_beside_pass"),
            transfer_bytes_beside_pass=constraints.get("transfer_bytes_beside_pass"),
            split_wide_layers=constraints.get("split_wide_layers"),
        )

    def declared_fields(self) -> dict[str, Any]:
        """Every field, a declared-only one only when set (one metadata rule, no per-key branch)."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if not (f.metadata.get("declared_only") and getattr(self, f.name) is None)
        }

    def capability_bits(self) -> dict[str, Any]:
        """The COMPLETE declaration, one entry per declared field.

        Derived from the dataclass rather than listed, so a capability added
        here reaches every consumer that serves this dict instead of quietly
        going unforwarded (which is how the retired ``schedule_policy`` enum
        once stayed invisible to search). Every bit must therefore be
        POPULATED by whoever builds the object — a served ``None`` means
        "this platform declares no core grid", never "we did not look".
        """
        return self.declared_fields()

    def permission_kwargs(self) -> dict[str, bool]:
        """The three permission bits the leaf packing helpers take.

        Kept for helpers whose signature is exactly those bits; the layout
        answer takes :meth:`layout_kwargs`, which also carries the scheduler.
        """
        return {
            "allow_neuron_splitting": self.allow_neuron_splitting,
            "allow_coalescing": self.allow_coalescing,
            "allow_scheduling": self.allow_scheduling,
        }

    def layout_kwargs(self) -> dict[str, Any]:
        """Everything the layout/verify entry points need to answer as deployment would.

        The permission bits PLUS the pass budget — the pass structure is not a property of the permission bits alone,
        and a layout answer computed without the budget describes a program the chip will never run.
        """
        declared = self.declared_fields()
        return {
            **self.permission_kwargs(),
            "max_schedule_passes": self.max_schedule_passes,
            **{f.name: declared[f.name] for f in fields(self)
               if f.metadata.get("declared_only") and f.name in declared and not (
                   f.metadata.get("walk_only") or f.metadata.get("order_only"))},
        }


@dataclass(frozen=True)
class MappingStrategy:
    """Derives the per-layer mapping decision (FC tiling mode) from a ChipCapabilities — the single place turning permissions into a concrete decision."""

    capabilities: ChipCapabilities

    @classmethod
    def resolve(cls, capabilities: ChipCapabilities) -> "MappingStrategy":
        """Resolve a strategy for the given declared capabilities."""
        return cls(capabilities=capabilities)

    @classmethod
    def from_permissions(
        cls,
        *,
        allow_coalescing: bool = False,
        allow_neuron_splitting: bool = False,
        allow_scheduling: bool = False,
    ) -> "MappingStrategy":
        """Resolve a strategy from the three raw permission bits."""
        return cls.resolve(ChipCapabilities(allow_coalescing=bool(allow_coalescing),
                                            allow_neuron_splitting=bool(allow_neuron_splitting),
                                            allow_scheduling=bool(allow_scheduling)))

    @property
    def allow_coalescing(self) -> bool:
        return self.capabilities.allow_coalescing

    @property
    def allow_neuron_splitting(self) -> bool:
        return self.capabilities.allow_neuron_splitting

    @property
    def allow_scheduling(self) -> bool:
        return self.capabilities.allow_scheduling

    @property
    def allow_per_layer_s(self) -> bool:
        """The EW1 RESERVED per-layer-S gate (no mapping decision consults it yet)."""
        return self.capabilities.allow_per_layer_s

    @property
    def max_schedule_passes(self) -> int:
        """The declared scheduled-build pass budget."""
        return self.capabilities.max_schedule_passes

    def permission_kwargs(self) -> dict[str, bool]:
        """The resolved mapping permission bits as layout/verify kwargs (allow_per_layer_s is a temporal gate, intentionally not spread here)."""
        return self.capabilities.permission_kwargs()

    def layout_kwargs(self) -> dict[str, Any]:
        """The permission bits PLUS the scheduling declaration (see ChipCapabilities)."""
        return self.capabilities.layout_kwargs()

    def tiling_mode(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool,
        bias_rows: int = 1,
    ) -> TilingMode:
        """Derive the FC tiling mode for one layer from shape × capabilities; raises WideFanInUnsupportedError when a wide fan-in cannot be mapped."""
        caps = self.capabilities
        return compute_fc_tiling_mode(in_features, out_features, caps.max_axons, caps.max_neurons, has_bias,
                                      caps.hardware_bias, caps.allow_coalescing, bias_rows)


def _declared_residency_plan(value: Any) -> dict:
    """A declared ``residency_plan`` judged by ``residency_declaration``, as a plain dict."""
    residency_declaration(value)
    return dict(value)
