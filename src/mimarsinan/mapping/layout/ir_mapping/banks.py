"""Shape-only weight-bank registration and bank-backed softcore emission."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from mimarsinan.mapping.layout.layout_source_view import LayoutSourceView
from mimarsinan.mapping.layout.layout_source_view_ops import total_size
from mimarsinan.mapping.platform.mapping_structure import (
    ChipCapabilities,
    MappingStrategy,
    compute_core_input_count,
)
from mimarsinan.mapping.support.bias_rows import param_encoded_bias_rows


class _LayoutIRMappingBanks:
    """Weight banks: registration, the bias-row view, and bank-backed cores.

    A bank's always-on row count is decided ONCE, at registration, and every
    core that references the bank reads it back — the shape-only walk and the
    weight-attaching mapper cannot disagree about the bank's geometry.
    """

    if TYPE_CHECKING:
        _next_bank_id: int
        _layout_weight_banks: Dict[int, Tuple[int, int]]
        _layout_bank_bias_rows: Dict[int, int]
        _sc_idx_to_bank_id: Dict[int, int]
        hardware_bias: bool
        max_axons: Optional[int]
        max_neurons: Optional[int]
        allow_coalescing: bool
        rows_per_input: int
        sign_rows: Any
        wide_layers: Any
        layout_softcores: list
        def _alloc_node_id(self) -> int: ...
        _emit_softcore_record: Callable[..., LayoutSourceView]


    def register_weight_bank(
        self,
        weights: Any,
        biases: Any = None,
        activation_scale=None,
        parameter_scale=None,
        input_activation_scale=None,
        perceptron_index: Optional[int] = None,
        bias_scale: Any = None,
    ) -> int:
        """Register a shared weight bank (shape only) and return its ID."""
        bank_id = self._next_bank_id
        self._next_bank_id += 1

        w_shape = getattr(weights, "shape", None)
        if w_shape is not None:
            out_features = int(w_shape[0])
            in_features = int(w_shape[1]) if len(w_shape) > 1 else 1
        else:
            out_features = 1
            in_features = 1

        has_bias = biases is not None
        bias_rows = self.param_encoded_bias_rows(
            bias_scale, parameter_scale, name=f"weight bank {bank_id}"
        )
        in_features_with_bias = compute_core_input_count(
            in_features, has_bias, self.hardware_bias, bias_rows
        )
        self._layout_weight_banks[bank_id] = (in_features_with_bias, out_features)
        self._layout_bank_bias_rows[bank_id] = bias_rows
        if self.sign_rows is not None:  # [U-AX] the bank's matrix, once: its instances read their rows of it
            self.sign_rows.bank(bank_id, weights, biases, hardware_bias=self.hardware_bias, bias_rows=bias_rows,
                                 perceptron_index=perceptron_index)
        return bank_id

    def param_encoded_bias_rows(
        self, bias_scale: Any, parameter_scale: Any, *, name: Any = None
    ) -> int:
        """Always-on rows one perceptron's parameter-encoded bias occupies.

        Read from the installed grids, never plumbed: the shape-only walk, the
        weight-attaching mapper and the packed chip all recover the same k.
        """
        return param_encoded_bias_rows(
            bias_scale, parameter_scale,
            hardware_bias=self.hardware_bias, name=name,
        )

    def kernel_parts(self, weights: Any, biases: Any = None, *, parameter_scale: Any = None, bias_scale: Any = None,
                     name: Any = None) -> List[Tuple[int, int]]:
        """The output ranges a shared kernel maps to, one bank each: the whole kernel, or under a declared
        ``split_wide_layers`` the parts of a kernel no pass of the chip holds."""
        out_features, fan_in = int(weights.shape[0]), int(weights.shape[1])
        if self.wide_layers is None:
            return [(0, out_features)]
        rows = compute_core_input_count(fan_in, biases is not None, self.hardware_bias,
                                        self.param_encoded_bias_rows(bias_scale, parameter_scale, name=name))
        return list(self.wide_layers.parts(rows, out_features))

    def add_shared_neural_core(
        self,
        *,
        input_sources,
        weight_bank_id: int,
        has_bias: bool = True,
        weight_row_slice: Optional[Tuple[int, int]] = None,
        name: Optional[str] = None,
        normalization_type: Optional[str] = None,
        activation_type: Optional[str] = None,
        perceptron_index: Optional[int] = None,
        perceptron_output_slice: Optional[Tuple[int, int]] = None,
        perceptron_output_column: Optional[int] = None,
        psum_group_id: Optional[int] = None,
        psum_role: Optional[str] = None,
        coalescing_group_id: Optional[int] = None,
        coalescing_role: Optional[str] = None,
    ) -> LayoutSourceView:
        """Emit a bank-backed neural softcore (one conv position); shape only (``IRMapping`` builds the core)."""
        bank_shape = self._layout_weight_banks.get(weight_bank_id)
        if bank_shape is None:
            raise ValueError(f"Unknown weight_bank_id={weight_bank_id}")
        _in_features_with_bias, bank_out_features = bank_shape

        in_count = compute_core_input_count(
            total_size(input_sources), has_bias, self.hardware_bias,
            self._layout_bank_bias_rows.get(weight_bank_id, 1),
        )

        if weight_row_slice is not None:
            out_features = weight_row_slice[1] - weight_row_slice[0]
        else:
            out_features = bank_out_features

        node_id = self._alloc_node_id()
        if self.sign_rows is not None:
            self.sign_rows.instance(node_id, weight_bank_id, rows=in_count, columns=weight_row_slice, name=name)
        sc_idx = len(self.layout_softcores)
        result = self._emit_softcore_record(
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
        if self.rows_per_input == 1:  # a per-axon split instance is not its bank's region: no bank residency
            self._sc_idx_to_bank_id[sc_idx] = weight_bank_id
        return result

    def _fc_bank_tiles(self, in_features, out_features, has_bias, bias_rows=1):
        """The output tiles of a multi-instance FC, one shared bank each: at most ``max_neurons`` columns, whole
        fan-in. A fan-in above ``max_axons`` keeps this tiling (its cores fuse) or refuses by name (``tiling_mode``)."""
        MappingStrategy.resolve(ChipCapabilities(
            max_axons=self.max_axons, max_neurons=self.max_neurons,
            hardware_bias=self.hardware_bias,
            allow_coalescing=self.allow_coalescing,
        )).tiling_mode(in_features, out_features, has_bias, bias_rows)
        chunk = out_features if self.max_neurons is None else int(self.max_neurons)
        return [(s, min(s + chunk, out_features)) for s in range(0, out_features, chunk)]
