"""ComputeOpMapper: host-side ComputeOp mapper for any nn.Module."""

from __future__ import annotations

import operator
from typing import Any, Sequence, cast

import torch
import torch.nn as nn

from mimarsinan.mapping.layout.layout_source_view_ops import (
    concat_source_views,
    stack_source_views,
)
from mimarsinan.mapping.mappers.base import Mapper
from mimarsinan.mapping.mappers.flowchart import FlowchartFCSpec, FlowchartNodeEstimate
from mimarsinan.mapping.mappers.scale_propagation import (
    apply_compute_op_scale_policy,
    mean_source_scale,
    present_source_scales,
)
from mimarsinan.mapping.support.batch_free_value import deployed_payload
from mimarsinan.mapping.support.gauge_channels import align_gauge, gauge_axis, gauge_channels, gauge_view
from mimarsinan.mapping.support.gridded_host_op import GriddedHostOp, rounded_output
from mimarsinan.mapping.support.compute_modules import (
    ComputeAdapter,
    ScaleNormalizingWrapper,
    checked_copy,
    unwritten_call,
)
from mimarsinan.mapping.support.scale_wrapper import unwrap_scale_wrapper
from mimarsinan.mapping.support.shape_probe import probe_module_io_shapes
from mimarsinan.models.nn.activations.value_quantizer import ValueGridQuantizer


class ShapeMismatchError(RuntimeError):
    """Multi-input ComputeOpMapper received broadcast-incompatible inputs."""


class ComputeOpMapper(Mapper):
    """Unified host-side ComputeOp mapper for any nn.Module; branches on source count and ndim.

    per_source_scales / output_scale, when populated, trigger a ScaleNormalizingWrapper at emission.
    """

    # Class-level defaults so models PICKLED before these fields existed
    # resolve them on unpickle (instance assignment shadows).
    is_wire_value_op: bool = False
    output_value_offset: torch.Tensor | None = None
    # Multi-source inputs of an elementwise op must broadcast; a module call's operands need not.
    elementwise_inputs: bool = True
    # Set by the converter: a traced value not carrying the batch on axis 0 alone (``HostValueBatchLayoutError``),
    # and the operator a refusal names wherever one can arise (that violation, or a value that is not a tensor).
    batch_layout_violation: str | None = None
    host_operator: str | None = None
    # Set by the converter for a call outside the declared operator set (named ``kept_operator``): the inputs another
    # node reads after it, which the call must not write in place at run time (``HostOpWriteError``, review round 15).
    kept_inputs: tuple = ()
    kept_operator: str | None = None
    # Set by the converter for a call the rule of a write takes as a copy (``operand_writes.COPY_GUARD``, review round
    # 16): ``(input index, its strides in the traced run, operator)``, checked at run time (``HostOpAliasError``).
    copy_guard: tuple | None = None
    # [U-SC2] set by the scale policy where a per-channel slot runs along a channel-first input's axis 1 (the wrapper's
    # ``channel_axis``); None keeps the last-axis broadcast.
    wrap_channel_axis: int | None = None

    def __init__(
        self,
        sources,
        module: nn.Module,
        *,
        input_shape: Sequence[int] | None = None,
        input_shapes: Sequence[Sequence[int] | None] | Sequence[int] | None = None,
        output_shape: Sequence[int] | None = None,
        module_kwargs: dict | None = None,
        output_index: int | None = None,
        name: str | None = None,
        elementwise_inputs: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(sources, Mapper):
            self._sources_list = [sources]
        else:
            self._sources_list = list(sources)
        if not self._sources_list:
            raise ValueError("ComputeOpMapper: at least one source is required")
        self.module = module
        if input_shapes is None and input_shape is not None:
            input_shapes = input_shape
        self.input_shapes = self._normalize_input_shapes(input_shapes)
        self.output_shape = tuple(output_shape) if output_shape is not None else None
        self.module_kwargs = dict(module_kwargs) if module_kwargs else {}
        self.output_index = output_index
        self.name = name
        if not elementwise_inputs:
            self.elementwise_inputs = False

        self.per_source_scales: list[torch.Tensor] | None = None
        self.output_scale: torch.Tensor | None = None
        # §6b contract-1: observed-traffic scale of a fan-in join (set by the
        # calibration batch); None everywhere else keeps both walks bit-identical.
        self.boundary_traffic_scale: float | None = None
        # Gauge classification (mark_wire_value_ops): a non-homogeneous
        # re-encoded op arms the wrapper even for uniform source scales.
        self.is_wire_value_op = False
        # [sigma-in-the-op] pre-training signed-seam lift, VALUE units; the
        # wrapper carries it wire-side (output_offset = this value).
        self.output_value_offset = None

    @property
    def sources(self) -> list[Mapper]:
        return list(self._sources_list)

    @property
    def output_grid(self) -> "ValueGridQuantizer | None":
        """The quantizer of the grid the host rounds this op's output on (``support/host_grids.py``), or None."""
        return cast("ValueGridQuantizer | None", self._modules.get("_output_grid"))

    def round_output(self, quantizer: "ValueGridQuantizer | None") -> None:
        """Round the op's output on ``quantizer``'s grid, as a part of the op in every forward and in the program."""
        self._modules.pop("_output_grid", None)
        if quantizer is not None:
            self._output_grid = quantizer

    def get_source_mappers(self):
        return [m for m in self._sources_list if m is not None]

    def combine_source_scales(
        self, source_scales: list[torch.Tensor]
    ) -> torch.Tensor:
        stacked = torch.stack([s.to(dtype=torch.float32) for s in source_scales])
        return stacked.mean(dim=0)

    def _traffic_lift(self, base: float) -> float:
        observed = getattr(self, "boundary_traffic_scale", None)
        if observed is None:
            return float(base)
        return max(float(base), float(observed))

    def propagate_source_scale(self, deps, out_scales):
        # [U-SC2] the vector a consumer folds is one gauge per channel of THIS op's output (a channel-changing op
        # re-spreads its gauge over its own channels), aligned after the policy and the traffic lift.
        vector = self._policy_source_scale(deps, out_scales)
        return None if vector is None else align_gauge(vector, gauge_channels(self))

    def _fan_in_gauges(self, deps, out_scales) -> list:
        """[U-TGAUGE3] The sources' gauges as the op reads them: where they differ in length (a layout's gauge per element
        beside a producer's per channel), each per-channel gauge laid over its operand's recorded sample along its own
        channel axis, so every operand's element is at its producer's gauge before the fan-in aligns them (the
        alignment spreads a shorter vector channel-major, a guess for a channels-last operand)."""
        present = present_source_scales(deps, out_scales)
        lengths = {int(torch.as_tensor(v).numel()) for v in present}
        shapes = self.input_shapes
        if len(lengths) <= 1 or shapes is None or len(shapes) != len(deps) or any(s is None for s in shapes):
            return present
        laid = []
        for dep, shape in zip(deps, shapes):
            if dep not in out_scales or shape is None:
                continue
            vector, like = out_scales[dep], torch.zeros((1, *tuple(int(d) for d in shape)))
            view = gauge_view(vector, like, gauge_axis(dep))
            laid.append(vector if view is None else view.expand_as(like).reshape(-1).to(torch.as_tensor(vector).dtype))
        return laid

    def _policy_source_scale(self, deps, out_scales):
        vector = apply_compute_op_scale_policy(self, self._fan_in_gauges(deps, out_scales))
        if vector is None or getattr(self, "boundary_traffic_scale", None) is None:
            return vector
        # The observed-traffic lift must present ONE scale to both walks — the
        # wire normalizer (boundary walk) and the consumer's weight fold (this
        # walk) — or NF↔SCM parity splits at the join.
        lifted = self._traffic_lift(float(vector.to(torch.float32).mean()))
        uniform = torch.full_like(vector, lifted)
        if getattr(self, "output_scale", None) is not None:
            self.output_scale = uniform.clone()
        return uniform

    def propagate_boundary_scale(self, deps, out_scales, default):
        # Currency coherence (calculus §11.2): an ARMED op's boundary
        # out-scale IS its buffer gauge — the re-encode must invert the
        # emitted wire exactly; unarmed ops keep the lifted pass-through.
        if self.output_scale is not None:
            return float(
                torch.as_tensor(self.output_scale).detach().to(torch.float64).mean()
            )
        return self._traffic_lift(mean_source_scale(deps, out_scales, float(default)))

    def flowchart_node_estimate(self, out_shape):
        is_unbound_add = (
            isinstance(getattr(self, "module", None), ComputeAdapter)
            and getattr(self.module, "fn", None) is operator.add
            and getattr(self.module, "_bound_count", 0) == 0
        )
        if not is_unbound_add:
            return FlowchartNodeEstimate()

        if out_shape is not None and len(out_shape) == 1:
            feat = int(out_shape[0])
            return FlowchartNodeEstimate(
                sw_text="SW perceptrons=0 (Add op)",
                fc_spec=FlowchartFCSpec(
                    in_features=2 * feat,
                    out_features=feat,
                    instances=1,
                    has_bias=False,
                ),
            )
        return FlowchartNodeEstimate()

    def _forward_rounded(self, x):
        out, grid = self._forward_with_module(self.module, x), self.output_grid
        return out if grid is None else rounded_output(grid, out)

    def _forward_impl(self, x):
        out = self._forward_rounded(x)
        if self.output_value_offset is not None:
            out = out + self.output_value_offset.to(
                dtype=out.dtype, device=out.device,
            )
        return out

    def _prepare_inputs(self, x) -> tuple:
        if len(self._sources_list) == 1:
            return (x,)
        inputs = tuple(x) if isinstance(x, (tuple, list)) else (x,)
        if self.elementwise_inputs:
            self._check_broadcastable(inputs)
        return inputs

    def _forward_with_module(self, module: nn.Module, x):
        inputs = self._prepare_inputs(x)
        out = unwritten_call(lambda given: module(*given, **self.module_kwargs), inputs, self.kept_inputs,
                             self.kept_operator or type(module).__name__, str(self.name))
        if self.copy_guard is not None:
            checked_copy(out, inputs, self.copy_guard, str(self.name))
        if self.output_index is not None:
            out = out[self.output_index]
        return out

    def forward_scale_normalized(self, x):
        """Wire-domain twin of the emitted ComputeOp: run the same
        ScaleNormalizingWrapper composition IR emission installs when the
        per-source scales are armed; identical to ``forward`` otherwise."""
        module = self._maybe_wrap_for_scales()
        if isinstance(module, ScaleNormalizingWrapper):
            # The wrapper now owns module_kwargs + output_index (it must select
            # the tuple element before scaling); do NOT re-select here.
            return module(*self._prepare_inputs(x))
        return self._forward_rounded(x)

    def _check_broadcastable(self, inputs: tuple) -> None:
        tensor_shapes = [
            tuple(t.shape) for t in inputs if isinstance(t, torch.Tensor)
        ]
        if len(tensor_shapes) < 2:
            return
        try:
            torch.broadcast_shapes(*tensor_shapes)
        except RuntimeError as exc:
            raise ShapeMismatchError(
                f"ComputeOpMapper(name={self.name!r}): inputs do not broadcast. "
                f"observed_shapes={tensor_shapes}, "
                f"recorded_input_shapes={self.input_shapes}"
            ) from exc

    def _map_to_ir(self, ir_mapping):
        source_arrays = [src.map_to_ir(ir_mapping) for src in self._sources_list]
        # The deployed program holds a batch-free operand as a constant (``batch_free_value.deployed_payload``).
        module = self._maybe_wrap_for_scales(deployed_payload(self.module))
        if len(source_arrays) == 1:
            return self._emit_unary(ir_mapping, source_arrays[0], module)
        return self._emit_multi(ir_mapping, source_arrays, module)

    def _maybe_wrap_for_scales(self, payload: nn.Module | None = None) -> nn.Module:
        payload, index = self.module if payload is None else payload, self.output_index
        if self.output_grid is not None:  # the grid selects the output it rounds
            payload, index = GriddedHostOp(payload, self.output_grid, index), None
        if self.per_source_scales is None or self.output_scale is None:
            return payload
        if len(self.per_source_scales) != len(self._sources_list):
            raise ValueError(
                f"ComputeOpMapper: per_source_scales length "
                f"({len(self.per_source_scales)}) does not match source count "
                f"({len(self._sources_list)})"
            )
        return ScaleNormalizingWrapper(
            payload, self.per_source_scales, self.output_scale,
            output_offset=self.output_value_offset,
            module_kwargs=self.module_kwargs or None,
            output_index=index,
            channel_axis=self.wrap_channel_axis,
        )

    def _emit_unary(self, ir_mapping, src_arr, module):
        if src_arr.ndim == 2 and self._is_per_instance_module(module) and self.input_shapes is None:
            oriented = self._orient_2d_for_columns(src_arr.transpose(), module)
            col_input_shape = (int(oriented.shape[0]),)
            input_shape, output_shape = self._resolve_shapes_for_input(col_input_shape)
            col_count = int(oriented.shape[1])
            outputs = []
            for i in range(col_count):
                col_sources = oriented[:, i]
                if hasattr(col_sources, "flatten"):
                    col_sources = col_sources.flatten()
                col_out = ir_mapping.add_compute_op(
                    input_sources=col_sources,
                    op_type=self._module_label(module),
                    params=self._build_params(module, input_shape=input_shape),
                    input_shape=input_shape,
                    output_shape=output_shape,
                    name=(f"{self.name}_col{i}" if self.name else None),
                )
                outputs.append(
                    col_out.flatten() if hasattr(col_out, "flatten") else col_out
                )
            result = stack_source_views(outputs, axis=1)
            return result.transpose()

        if self.input_shapes is not None:
            input_shape_in = self.input_shapes[0]
            flat_sources = src_arr.flatten() if hasattr(src_arr, "flatten") else src_arr
        elif src_arr.ndim >= 2:
            input_shape_in = tuple(int(d) for d in src_arr.shape)
            flat_sources = src_arr.flatten() if hasattr(src_arr, "flatten") else src_arr
        elif src_arr.ndim == 1:
            input_shape_in = (int(src_arr.shape[0]),)
            flat_sources = src_arr
        else:
            input_shape_in = None
            flat_sources = src_arr

        input_shape, output_shape = self._resolve_shapes_for_input(input_shape_in)
        return ir_mapping.add_compute_op(
            input_sources=flat_sources,
            op_type=self._module_label(module),
            params=self._build_params(module, input_shape=input_shape),
            input_shape=input_shape,
            output_shape=output_shape,
            name=self.name,
        )

    def _emit_multi(self, ir_mapping, source_arrays, module):
        flat_sources = [
            arr.flatten() if hasattr(arr, "flatten") else arr
            for arr in source_arrays
        ]
        input_shapes = self._resolved_multi_input_shapes(source_arrays, module)
        output_shape = self.output_shape or self._probe_multi(module, input_shapes)
        return ir_mapping.add_compute_op(
            input_sources=concat_source_views(flat_sources),
            op_type=self._module_label(module),
            params=self._build_params(
                module, input_shapes=[tuple(s) for s in input_shapes],
            ),
            input_shape=None,
            output_shape=tuple(output_shape),
            name=self.name,
        )

    def _build_params(
        self,
        module: nn.Module,
        *,
        input_shape: tuple | None = None,
        input_shapes: list[tuple] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"module": module}
        if input_shape is not None:
            params["input_shape"] = tuple(input_shape)
        if input_shapes is not None:
            params["input_shapes"] = input_shapes
        if self.module_kwargs:
            params["module_kwargs"] = dict(self.module_kwargs)
        if self.output_index is not None:
            params["output_index"] = self.output_index
        return params

    def _resolve_shapes_for_input(
        self, input_shape: tuple[int, ...] | None,
    ) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
        if self.output_shape is not None or input_shape is None:
            return input_shape, self.output_shape

        probed = probe_module_io_shapes(
            self.module,
            input_shape,
            module_kwargs=self.module_kwargs or None,
            output_index=self.output_index, owner=self.name, operator=self.host_operator,
        )
        return input_shape, probed.output_shape

    def _resolved_multi_input_shapes(
        self, source_arrays, module: nn.Module,
    ) -> list[tuple[int, ...]]:
        if self.input_shapes is not None:
            resolved: list[tuple[int, ...]] = []
            for shape in self.input_shapes:
                if shape is None:
                    raise ValueError(
                        f"ComputeOpMapper(name={self.name!r}): multi-input mapping "
                        f"requires a concrete shape for every entry of input_shapes, "
                        f"got {self.input_shapes}"
                    )
                resolved.append(tuple(shape))
            return resolved
        return [tuple(int(d) for d in arr.shape) for arr in source_arrays]

    def _probe_multi(
        self, module: nn.Module, input_shapes: list[tuple[int, ...]],
    ) -> tuple[int, ...]:
        probed = probe_module_io_shapes(
            self.module,
            input_shapes,
            module_kwargs=self.module_kwargs or None,
            output_index=self.output_index, owner=self.name, operator=self.host_operator,
        )
        return probed.output_shape

    @staticmethod
    def _normalize_input_shapes(
        input_shapes,
    ) -> tuple[tuple[int, ...] | None, ...] | None:
        if input_shapes is None:
            return None
        if len(input_shapes) == 0:
            return None
        first = input_shapes[0]
        if first is None or isinstance(first, (tuple, list)):
            return tuple(
                tuple(int(d) for d in s) if s is not None else None
                for s in input_shapes
            )
        return (tuple(int(d) for d in input_shapes),)

    @staticmethod
    def _module_label(module: nn.Module) -> str:
        display = getattr(module, "display_name", None)
        if isinstance(display, str):
            return display
        return type(module).__name__

    @classmethod
    def _is_per_instance_module(cls, module: nn.Module) -> bool:
        module = unwrap_scale_wrapper(module)  # the emission geometry follows the wrapped payload
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            return True
        if isinstance(module, nn.Sequential) and len(module) > 0:
            return isinstance(module[0], (nn.Linear, nn.Conv1d, nn.Conv2d))
        # Duck-type Perceptron without importing it (would pull in models/).
        if hasattr(module, "layer") and isinstance(
            getattr(module, "layer", None), nn.Linear,
        ):
            return True
        return False

    @classmethod
    def _orient_2d_for_columns(cls, src_arr, module: nn.Module):
        module = unwrap_scale_wrapper(module)  # the emission geometry follows the wrapped payload
        in_features = getattr(module, "in_features", None)
        if in_features is None:
            first_submodule = getattr(module, "0", None)
            if first_submodule is not None:
                in_features = getattr(first_submodule, "in_features", None)
        if in_features is not None:
            if src_arr.shape[0] != in_features and src_arr.shape[1] == in_features:
                return src_arr.T
        return src_arr

