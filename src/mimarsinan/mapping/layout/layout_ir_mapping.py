from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from mimarsinan.mapping.layout.layout_source_view import LayoutSourceView
from mimarsinan.mapping.layout.layout_source_view_ops import (
    node_ids_of,
    total_size,
)
from mimarsinan.mapping.layout.layout_types import (
    NO_GRID,
    ROWS_LOGICAL,
    ROWS_UPPER_BOUND,
    LayoutSoftCoreSpec,
    PhysicalRows,
)
from mimarsinan.mapping.layout.ir_mapping import (
    _LayoutIRMappingBanks,
    _LayoutIRMappingFC,
    _LayoutIRMappingFinalize,
)
from mimarsinan.mapping.noc.wire_census import record_emission_census
from mimarsinan.mapping.platform.mapping_structure import compute_core_input_count


@dataclass
class LayoutIRMapping(_LayoutIRMappingFinalize, _LayoutIRMappingFC, _LayoutIRMappingBanks):
    """Shape-only mapping backend: the single source of truth for softcore
    emission decisions (tiling mode, psum decomposition, coalescing, bias-axon
    counting, shared-bank wiring). ``IRMapping`` subclasses it to attach weights."""

    max_axons: Optional[int]
    max_neurons: Optional[int]
    allow_coalescing: bool = False
    hardware_bias: bool = False
    onchip_residual_merge: bool = False
    # Wire-census collection reads every deferred input view's cells (as cell
    # codes, kept per view: ``LayoutSourceView.cell_codes``), so it is opt-in:
    # only a walk whose caller needs NoC traffic pays it.
    collect_wire_census: bool = False
    # Rows per logical input (2 under per-axon sign): the tiler's plan, and the rows of a walk that reads no weights.
    rows_per_input: int = 1
    # [U-AX] The per-axon row census of a walk that holds the network's weights (``ir_mapping.sign_rows``, built by the
    # caller from the declared weight grid): each core's rows read from its weights on the build's grid (1 + mixed per
    # row, the build's rule); None: two per input, an upper bound. ``physical_rows`` states which, by name.
    sign_rows: Any = None
    # The declared cut of kernels no pass holds (``support/wide_layers.WideLayerSplit``); None: every kernel whole.
    wide_layers: Any = None
    # [U-E2 H-1] The declared lane plan applied as the walk goes (``lanes.shape_walk.LaneWalk``); None: lane-free.
    lane_walk: Any = None

    def __post_init__(self):
        self.max_axons = int(self.max_axons) if self.max_axons is not None else None
        self.max_neurons = int(self.max_neurons) if self.max_neurons is not None else None
        self.allow_coalescing = bool(self.allow_coalescing)
        self.hardware_bias = bool(self.hardware_bias)
        self.onchip_residual_merge = bool(self.onchip_residual_merge)
        if int(self.rows_per_input) == 1:  # one row per input: a per-synapse walk reads no weights
            self.sign_rows = None
            self.physical_rows = PhysicalRows(ROWS_LOGICAL)
        else:  # settled by the census after the walk (``map``)
            self.physical_rows = PhysicalRows(ROWS_UPPER_BOUND,
                                              NO_GRID if self.sign_rows is None else "the walk has not run")

        self._next_node_id = 0
        self._coalescing_group_counter = 0
        self._psum_group_counter = 0
        self._next_bank_id = 0

        self.layout_softcores: List[LayoutSoftCoreSpec] = []
        self.output_sources: np.ndarray = np.array([])
        self.host_side_segment_count: int = 0
        self.layout_preview: Dict[str, Any] | None = None

        self._node_input_node_ids: Dict[int, Set[int]] = {}
        self._node_wire_census: Dict[int, Any] = {}
        self._node_id_to_softcore_idx: Dict[int, int] = {}
        self._node_is_neural: Dict[int, bool] = {}
        self._node_host_labels: Dict[int, Dict[str, str]] = {}
        self._host_io: Dict[int, Tuple[int, int, Any, Any, Any]] = {}  # [U-J] support/host_boundary.py reads it
        self._sc_idx_to_perceptron_index: Dict[int, Optional[int]] = {}

        self._layout_weight_banks: Dict[int, Tuple[int, int]] = {}
        self._layout_bank_bias_rows: Dict[int, int] = {}
        self._sc_idx_to_bank_id: Dict[int, int] = {}

    def _alloc_node_id(self) -> int:
        node_id = self._next_node_id
        self._next_node_id += 1
        return node_id

    def run_after(self, node_id: int, producers: Set[int]) -> None:
        """Run ``node_id`` right after the last of ``producers`` in program order (without one, where it was emitted).
        Recorded only for a moved node: a program that holds its walk is unchanged where nothing moves."""
        self.__dict__.setdefault("_runs_after", {})[int(node_id)] = frozenset(int(p) for p in producers)

    def program_order(self) -> List[int]:
        """The walk's node ids in the order the program runs them, which the builder's segments are cut from: the order
        they were emitted in, but for the nodes ``run_after`` moved. ``IRMapping`` hands its IR's nodes over in it."""
        moved: Dict[int, FrozenSet[int]] = self.__dict__.get("_runs_after", {})
        order: List[int] = []
        for node_id in sorted(self._node_is_neural):
            after = [k + 1 for k, other in enumerate(order) if other in moved[node_id]] if node_id in moved else []
            order.insert(after[-1] if after else len(order), node_id)
        return order

    def _extract_input_node_ids(self, input_sources) -> Set[int]:
        """Set of producer node ids feeding ``input_sources``."""
        return node_ids_of(input_sources)

    def _emit_softcore_record(
        self,
        *,
        node_id: int,
        input_count: int,
        output_count: int,
        name: Optional[str],
        input_sources,
        perceptron_index: Optional[int],
        coalescing_group_id: Optional[int] = None,
        psum_group_id: Optional[int] = None,
        coalescing_role: Optional[str] = None,
    ) -> LayoutSourceView:
        """Record a softcore shape under ``node_id``; a 1-D view over its outputs ([W04] its coalescing group, [U-CG]
        and role)."""
        if self.lane_walk is not None:
            self.lane_walk.on_emit(self, node_id, input_sources, perceptron_index, psum_group_id)
        self._node_input_node_ids[node_id] = self._extract_input_node_ids(input_sources)
        if self.collect_wire_census:
            record_emission_census(
                self._node_wire_census, node_id, input_sources, input_count)
        self._node_is_neural[node_id] = True

        sc_idx = len(self.layout_softcores)
        self._node_id_to_softcore_idx[node_id] = sc_idx
        self._sc_idx_to_perceptron_index[sc_idx] = (
            int(perceptron_index) if perceptron_index is not None else None
        )

        self.layout_softcores.append(LayoutSoftCoreSpec(
            input_count=int(input_count) * self.rows_per_input, output_count=int(output_count), residency_class_id=0,
            latency_tag=None, name=name, coalescing_group_id=coalescing_group_id, coalescing_role=coalescing_role))
        return LayoutSourceView.from_producer(
            producer_node_id=node_id,
            shape=(int(output_count),),
        )

    def map(self, model_representation) -> np.ndarray:
        """Run ``map_to_ir`` over the mapper graph and finalise metadata.

        ``onchip_residual_merge`` on lowers each param-free residual add to an
        on-chip signed-IF merge core (Tier-1); off keeps the byte-identical host add.
        """
        if self.onchip_residual_merge:
            from mimarsinan.mapping.support.residual_merge import (
                lower_residual_adds_to_onchip_merge,
            )

            lower_residual_adds_to_onchip_merge(model_representation)
        output_sources = model_representation.map_to_ir(self)
        self.output_sources = output_sources
        if self.lane_walk is not None:
            self.lane_walk.finalize(self)
        if self.sign_rows is not None:
            self.physical_rows = self.sign_rows.settle(self)
        self._finalize_softcores()
        return output_sources

    def collect_layout_softcores(self, model_representation) -> List[LayoutSoftCoreSpec]:
        """Back-compat entry point for shape-only callers (wizard / search).

        Side-effect-free on the model: the walk-scoped IR memos are cleared so
        estimate/telemetry callers (GUI step snapshot) cannot pin un-picklable
        LayoutSourceView closures on a live pipeline model.
        """
        try:
            self.map(model_representation)
        finally:
            clear = getattr(model_representation, "clear_ir_caches", None)
            if callable(clear):
                clear()
        return list(self.layout_softcores)

    def add_compute_op(
        self,
        input_sources,
        op_type: str,
        params=None,
        input_shape=None,
        output_shape=None,
        name: Optional[str] = None,
    ) -> LayoutSourceView:
        """Record a compute-op's dependencies; a view over its outputs (shape-only: no ComputeOp is built)."""
        if self.lane_walk is not None and self.lane_walk.absorbs(params, name):
            return self.lane_walk.absorb(self, input_sources, params, input_shape, output_shape, name)
        if output_shape is not None:
            output_size = 1
            for d in output_shape:
                output_size *= d
            view_shape: Tuple[int, ...] = tuple(int(d) for d in output_shape)
        else:
            output_size = total_size(input_sources)
            view_shape = (output_size,)

        node_id = self._alloc_node_id()
        self._node_input_node_ids[node_id] = self._extract_input_node_ids(input_sources)
        self._node_is_neural[node_id] = False
        self._node_host_labels[node_id] = {
            "name": str(name) if name else str(op_type or "host"),
            "op_type": str(op_type or ""),
        }
        self._host_io[node_id] = (total_size(input_sources), int(output_size), params or {}, input_shape, output_shape)

        return LayoutSourceView.from_producer(
            producer_node_id=node_id,
            shape=view_shape,
        )

    def add_neural_core(
        self,
        *,
        input_sources,
        weights: Any,
        biases: Any = None,
        activation_scale: Any = None,
        parameter_scale: Any = None,
        input_activation_scale: Any = None,
        bias_scale: Any = None,
        name: Optional[str] = None,
        normalization_type: Optional[str] = None,
        activation_type: Optional[str] = None,
        perceptron_index: Optional[int] = None,
        perceptron_input_slice: Optional[Tuple[int, int]] = None,
        perceptron_output_slice: Optional[Tuple[int, int]] = None,
        perceptron_output_column: Optional[int] = None,
        psum_group_id: Optional[int] = None,
        psum_role: Optional[str] = None,
        coalescing_group_id: Optional[int] = None,
        coalescing_role: Optional[str] = None,
    ) -> LayoutSourceView:
        """Emit a single neural softcore (owned weights); shape only (``IRMapping`` builds the core)."""
        in_features = total_size(input_sources)
        out_features = int(getattr(weights, "shape", [0])[0])
        has_bias = biases is not None
        bias_rows = self.param_encoded_bias_rows(bias_scale, parameter_scale, name=name)
        in_count = compute_core_input_count(in_features, has_bias, self.hardware_bias, bias_rows)

        node_id = self._alloc_node_id()
        if self.sign_rows is not None:
            self.sign_rows.owned(node_id, weights, biases, hardware_bias=self.hardware_bias, bias_rows=bias_rows,
                                 perceptron_index=perceptron_index, rows=in_count, name=name)
        return self._emit_softcore_record(
            node_id=node_id,
            input_count=in_count,
            output_count=out_features,
            name=name,
            input_sources=input_sources,
            perceptron_index=perceptron_index,
            coalescing_group_id=coalescing_group_id,
            psum_group_id=psum_group_id,
            coalescing_role=coalescing_role,
        )
