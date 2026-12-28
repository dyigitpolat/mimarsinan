"""Convolution mappers: perceptron-style (shared-weight)."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from mimarsinan.mapping.mappers.base import Mapper
from mimarsinan.mapping.mappers.conv_helpers import map_shared_weight_conv
from mimarsinan.mapping.mappers.conv_unfold import (
    ConvPatchGather,
    conv_patch_gather,
    conv_slot_unfold,
)
from mimarsinan.mapping.mappers.grouped_conv import grouped_source_scale, refuse_one_patch
from mimarsinan.mapping.mappers.flowchart import FlowchartFCSpec, FlowchartNodeEstimate
from mimarsinan.mapping.mappers.scale_propagation import (
    perceptron_boundary_scale,
    perceptron_per_source_scale,
)
from mimarsinan.mapping.mappers.slot_unfold import SerialSlotUnfold
from mimarsinan.models.perceptron_mixer.perceptron import Perceptron
from mimarsinan.transformations.pruning.committed_masks import commit_layer_pruning
from mimarsinan.transformations.perceptron.position_forward import (
    add_position_offsets,
    conv_positions,
    reads_positions,
)


class Conv2DPerceptronMapper(Mapper):
    """2D convolution: efficient nn.Conv2d forward; shared-weight Perceptron (im2col+matmul) in IR, tiled as needed."""

    #: Groups of the kernel; a grouped one holds each output's own group (``grouped_conv``).
    groups: int = 1

    def __init__(
        self,
        source_mapper,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
        bias: bool = True,
        max_neurons: int | None = None,
        max_axons: int | None = None,
        use_batchnorm: bool = True,
        name: str = "Conv2DPerceptron",
        base_activation_name=None,
        groups: int = 1,
    ):
        super().__init__(source_mapper)

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        if isinstance(kernel_size, tuple):
            self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        else:
            k = int(kernel_size)
            self.kernel_size = (k, k)

        if isinstance(stride, tuple):
            self.stride = (int(stride[0]), int(stride[1]))
        else:
            s = int(stride)
            self.stride = (s, s)

        if isinstance(padding, tuple):
            self.padding = (int(padding[0]), int(padding[1]))
        else:
            p = int(padding)
            self.padding = (p, p)

        if isinstance(dilation, tuple):
            self.dilation = (int(dilation[0]), int(dilation[1]))
        else:
            d = int(dilation)
            self.dilation = (d, d)

        self.bias = bool(bias)
        self.name = str(name)
        self.use_batchnorm = bool(use_batchnorm)
        self.max_neurons = max_neurons
        if int(groups) != 1:
            self.groups = int(groups)

        k_h, k_w = self.kernel_size
        patch_size = self.in_channels // self.groups * k_h * k_w

        self.perceptron = Perceptron(
            output_channels=self.out_channels,
            input_features=patch_size,
            normalization=(nn.LazyBatchNorm1d() if self.use_batchnorm else nn.Identity()),
            bias=self.bias,
            base_activation_name=base_activation_name,
            name=f"{self.name}_full",
        )
        # _forward_impl drives the shared perceptron through F.conv2d, so its
        # activation output is [B, C, H, W] — channels-first.
        self.perceptron.output_channel_axis = 1

    def __setstate__(self, state):
        super().__setstate__(state)
        # Caches saved before the layout declaration: the owner re-declares it.
        self.perceptron.output_channel_axis = 1

    def owned_perceptron_groups(self):
        return [[self.perceptron]]

    def patch_gather(self, input_shape) -> ConvPatchGather:
        """This convolution's unfold over an ``(C, H, W)`` input: the slot table the NF event-serial twin folds
        through, pinned equal to the IR mapping's gather (``conv_helpers.gather_conv_patches``) by test."""
        refuse_one_patch(self)
        c_in, h_in, w_in = (int(v) for v in input_shape)
        if c_in != self.in_channels:
            raise ValueError(
                f"{self.name}: expected in_channels={self.in_channels}, got {c_in}"
            )
        return conv_patch_gather(
            in_channels=self.in_channels,
            source_grid=(h_in, w_in),
            kernel=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )

    def serial_slot_unfold(self, *, input_shape, n_slots: int) -> SerialSlotUnfold:
        del n_slots  # the twin checks the table against its own weight
        return conv_slot_unfold(self.patch_gather(input_shape))

    def propagate_source_scale(self, deps, out_scales):
        if self.groups > 1:
            return grouped_source_scale(self, deps, out_scales)
        return perceptron_per_source_scale(self, deps, out_scales)

    def propagate_boundary_scale(self, deps, out_scales, default):
        return perceptron_boundary_scale(self, deps, out_scales, default)

    def flowchart_node_estimate(self, out_shape):
        k_h, k_w = self.kernel_size
        in_f = int(self.in_channels // self.groups * k_h * k_w)
        out_f = int(self.out_channels)
        sw_text = (
            f"SW perceptrons=1 (shared conv weights, patch={in_f}, "
            f"out_channels={out_f})"
        )
        if out_shape is not None and len(out_shape) == 3:
            _, h, w = out_shape
            inst = int(h * w)
        else:
            inst = 1
        return FlowchartNodeEstimate(
            sw_text=sw_text,
            fc_spec=FlowchartFCSpec(
                in_features=in_f,
                out_features=out_f,
                instances=inst,
                has_bias=bool(self.bias),
            ),
        )

    def _forward_impl(self, x):
        if x.dim() != 4:
            raise ValueError(
                f"{self.name}: expected input (B,C,H,W), got shape {tuple(x.shape)}"
            )

        x = self.perceptron.input_activation(x)

        # F.conv2d reads raw weights without calling layer.__call__, so the
        # pruning pre-hooks never fire here; commit the masks directly.
        commit_layer_pruning(self.perceptron.layer)
        if reads_positions(self.perceptron):  # [U-PFOLD] each output position at its patch fold's row
            y = conv_positions(self.perceptron, x, self.kernel_size, self.stride, self.padding, self.dilation)
        else:
            w = self.perceptron.layer.weight.view(
                self.out_channels, self.in_channels // self.groups, self.kernel_size[0], self.kernel_size[1]
            )
            # Read the LIVE additive term, never the construction-time ``self.bias``
            # flag: Normalization Fusion replaces a bias-free layer with a
            # bias-carrying one holding the folded BN bias, and gating on the stale
            # flag silently dropped it from the forward (measured -0.44 accuracy on
            # the bias-free CIFAR ResNet-20 at the fusion step).
            b = self.perceptron.layer.bias

            y = F.conv2d(
                x, w, b,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
            )

        if self.use_batchnorm or not isinstance(self.perceptron.normalization, nn.Identity):
            b_sz, c_sz, h_sz, w_sz = y.shape
            y = y.view(b_sz, c_sz, -1)
            y = self.perceptron.normalization(y)
            y = y.view(b_sz, c_sz, h_sz, w_sz)

        y = add_position_offsets(self.perceptron, y)
        y = self.perceptron.scaler(y)
        y = self.perceptron.activation(y)
        if self.training:
            y = self.perceptron.regularization(y)

        return y

    def _map_to_ir(self, ir_mapping):
        input_sources = self.require_source_mapper().map_to_ir(ir_mapping)
        return map_shared_weight_conv(
            self, ir_mapping, input_sources,
            kernel_size=self.kernel_size, stride=self.stride,
            padding=self.padding, dilation=self.dilation, layout="(C,H,W)",
        )
