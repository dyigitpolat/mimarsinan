"""LIF activation and cycle-accurate helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from mimarsinan.models.nn.activations.bias_mode import validate_bias_mode
from mimarsinan.models.nn.lif_kernels import NeuronLattice, membrane_lattice_scale, window_count_forward

if TYPE_CHECKING:
    from spikingjelly.activation_based.surrogate import SurrogateFunctionBase


def uniform_encode_to_spike_train(rate: torch.Tensor, T: int) -> torch.Tensor:
    """Encode rates in [0, 1] to a uniform-spaced spike train of length T."""
    from mimarsinan.spiking.spike_trains import uniform_spike_train

    return uniform_spike_train(rate, T)


def run_cycle_accurate(
    model,
    x: torch.Tensor,
    T: int,
    forward_fn=None,
) -> torch.Tensor:
    """Drive a model in cycle-accurate mode and return mean output."""
    from spikingjelly.activation_based import functional

    if forward_fn is None:
        forward_fn = model.forward

    from mimarsinan.spiking.spike_trains import uniform_spike_train

    spike_train = uniform_spike_train(x, T)
    lif_modules = [m for m in model.modules() if isinstance(m, LIFActivation)]
    for m in lif_modules:
        m.set_cycle_accurate(True)
    functional.reset_net(model)
    try:
        outputs = [forward_fn(spike_train[t]) for t in range(T)]
    finally:
        for m in lif_modules:
            m.set_cycle_accurate(False)
    return torch.stack(outputs, dim=0).mean(dim=0)


class _StrictHeavisideFunction(torch.autograd.Function):
    """Strict (x > 0) forward with spikingjelly ATan-surrogate backward."""

    @staticmethod
    def forward(ctx, x, alpha):
        if x.requires_grad:
            ctx.save_for_backward(x)
            ctx.alpha = alpha
        return (x > 0).to(x)

    @staticmethod
    def backward(ctx, *grad_outputs):
        from spikingjelly.activation_based import surrogate

        grad_output, = grad_outputs
        x, = ctx.saved_tensors
        return surrogate.atan_backward(grad_output, x, ctx.alpha)


class StrictATanSurrogate(nn.Module):
    """Strict-firing analogue of spikingjelly's ATan surrogate."""

    def __init__(self, alpha: float = 2.0, spiking: bool = True):
        super().__init__()
        self.alpha = float(alpha)
        self.spiking = bool(spiking)

    def set_spiking_mode(self, spiking: bool) -> None:
        self.spiking = bool(spiking)

    def extra_repr(self) -> str:
        return f"alpha={self.alpha}, spiking={self.spiking}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spiking:
            return _StrictHeavisideFunction.apply(x, self.alpha)
        return (math.pi / 2 * self.alpha * x).atan() / math.pi + 0.5


_lattice_if_node_cls = None


def _make_lattice_if_node_class():
    """Subclass IFNode with the exact chip-lattice membrane projection
    (normalized membranes are multiples of 1/(2*theta_int); float noise must
    never decide a tie). Cached; resolvable by qualname for pickling."""
    global _lattice_if_node_cls
    if _lattice_if_node_cls is not None:
        return _lattice_if_node_cls

    from spikingjelly.activation_based import neuron

    from mimarsinan.models.nn.lif_kernels import (
        in_measurement_plane,
        snap_membrane_to_lattice,
    )

    class _LatticeIFNode(neuron.IFNode):
        # Snaps only inside measurement_plane(): snapped training corrupted
        # surrogates; snapped telemetry steered keep-best (n8b/n8d).
        lattice_scale: "float | NeuronLattice | None" = None
        membrane_leak: Any = None  # armed for one hop's window (``models.spiking.membrane_leak.leaking_node``)

        def _snapped_scale(self) -> "float | NeuronLattice | None":
            scale = self.lattice_scale
            return scale if scale is not None and in_measurement_plane() else None

        def single_step_forward(self, x):
            scale = self._snapped_scale()
            if scale is None and self.membrane_leak is None:
                return super().single_step_forward(x)
            self.v_float_to_tensor(x)
            self.neuronal_charge(x)
            if scale is not None:
                snap_membrane_to_lattice(self.v, scale)
            spike = self.neuronal_fire()
            self.neuronal_reset(spike)
            if self.membrane_leak is not None:
                self.v = self.membrane_leak(self.v, on_lattice=scale is not None)
            return spike

        def multi_step_forward(self, x_seq):
            # Snap in EVERY mode: the fused eval kernel bypasses
            # single_step_forward, so rate-mode ties were dust-decided (n7).
            if self._snapped_scale() is None:
                return super().multi_step_forward(x_seq)
            return torch.stack([self.single_step_forward(x) for x in x_seq])

    _LatticeIFNode.__module__ = __name__
    _LatticeIFNode.__qualname__ = "_LatticeIFNode"
    _lattice_if_node_cls = _LatticeIFNode
    return _LatticeIFNode


def __getattr__(name: str):
    # PEP 562: unpickling resolves _LatticeIFNode by module attribute.
    if name == "_LatticeIFNode":
        return _make_lattice_if_node_class()
    raise AttributeError(name)


class LIFActivation(nn.Module):
    """Multi-timestep integrate-and-fire activation with surrogate gradient."""

    _VALID_THRESHOLDING_MODES = ("<", "<=")
    _serial_fold = None  # [ODIN P2] the armed event-serial fold; None is every historical instance.
    channel_axis = -1  # [U-PFOLD] its perceptron's output channel axis (``Perceptron`` stamps it)
    _window_count_mode = False  # [U-LIF2 W10] the walk's count branch (``lif_kernels.window_counts``)

    def __init__(
        self,
        T: int,
        activation_scale: nn.Parameter | torch.Tensor | float,
        thresholding_mode: str = "<=",
        firing_mode: str = "Default",
        bias_mode: str = "on_chip",
        membrane_init: float = 0.0,
    ):
        super().__init__()
        self.T = int(T)
        # LIF integrates the post-bias pre-activation, so bias_mode is stored for config fidelity only and never branches the dynamics.
        self.bias_mode = validate_bias_mode(bias_mode)
        if isinstance(activation_scale, (int, float)):
            activation_scale = nn.Parameter(
                torch.tensor(float(activation_scale)), requires_grad=False
            )
        self.activation_scale = activation_scale

        if thresholding_mode not in self._VALID_THRESHOLDING_MODES:
            raise ValueError(
                f"LIFActivation thresholding_mode must be one of "
                f"{self._VALID_THRESHOLDING_MODES!r}; got {thresholding_mode!r}"
            )
        self.thresholding_mode = thresholding_mode
        self.firing_mode = firing_mode

        from spikingjelly.activation_based import surrogate
        from mimarsinan.chip_simulation.firing_strategy import FiringStrategyFactory

        v_reset = FiringStrategyFactory.from_config(
            {"firing_mode": firing_mode, "thresholding_mode": thresholding_mode, "spiking_mode": "lif"}
        ).training_lif_v_reset()

        if thresholding_mode == "<":
            # Duck-typed stand-in: IFNode's torch backend only calls the surrogate module.
            surrogate_fn = cast("SurrogateFunctionBase", StrictATanSurrogate())
            preferred_backend = "torch"
        else:
            surrogate_fn = surrogate.ATan()
            preferred_backend = "cupy" if torch.cuda.is_available() else "torch"

        node_cls = _make_lattice_if_node_class()
        try:
            self.if_node = node_cls(
                v_threshold=1.0,
                v_reset=v_reset,
                surrogate_function=surrogate_fn,
                step_mode="m",
                backend=preferred_backend,
            )
        except (ImportError, RuntimeError, AttributeError):
            self.if_node = node_cls(
                v_threshold=1.0,
                v_reset=v_reset,
                surrogate_function=surrogate_fn,
                step_mode="m",
                backend="torch",
            )

        # Window-start membrane guard [calculus sec.15.11]: installed as the
        # IFNode's reset value so EVERY reset path restores it (spike-time
        # v_reset semantics stay untouched).
        self.membrane_init = float(membrane_init)
        if self.membrane_init != 0.0:
            self.if_node.set_reset_value("v", self.membrane_init)
            self.if_node.v = self.membrane_init

        self._cycle_accurate_mode = False
        self.use_cycle_accurate_trains = False

    @property
    def activation_type(self) -> str:
        return "LIF"

    def extra_repr(self) -> str:
        return f"T={self.T}, thresholding_mode={self.thresholding_mode!r}, membrane_init={self.membrane_init}"

    def set_cycle_accurate(self, mode: bool) -> None:
        """Toggle single-step (cycle-accurate) vs multi-step (rate) forward."""
        from spikingjelly.activation_based import functional

        self._cycle_accurate_mode = bool(mode)
        self.if_node.step_mode = "s" if mode else "m"
        functional.reset_net(self.if_node)

    def set_membrane_lattice(self, theta_int) -> None:
        """Arm (or clear) the integer-chip membrane lattice: normalized
        membranes snap to the 1/(2*theta_int) grid between charge and fire
        so float noise never decides a tie (nevresim parity); a per-neuron
        ``NeuronLattice`` [U-PCH] arms one grid per neuron."""
        self.if_node.lattice_scale = membrane_lattice_scale(theta_int)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._cycle_accurate_mode:
            return self._forward_single_step(x)
        if self._window_count_mode:
            return window_count_forward(self, x)
        spikes, safe_scale = self._spikes_and_scale(x)
        rate = spikes.mean(dim=0)
        return rate * safe_scale

    def forward_spiking(self, x: torch.Tensor) -> torch.Tensor:
        """Return the actual (T, B, ...) LIF spike train."""
        if self.use_cycle_accurate_trains:
            from mimarsinan.spiking.spike_trains import lif_spike_train

            return lif_spike_train(x, self, self.T)
        spikes, _ = self._spikes_and_scale(x)
        return spikes

    def _safe_scale(self, x: torch.Tensor) -> torch.Tensor | float:
        """``activation_scale`` floored away from zero, on ``x``'s device/dtype."""
        scale = self.activation_scale
        if isinstance(scale, torch.Tensor):
            safe = scale.to(device=x.device, dtype=x.dtype).clamp(min=1e-12)
            axis = int(getattr(self, "channel_axis", -1)) % max(x.dim(), 1)  # [U-PFOLD, S-12] its perceptron's axis
            return safe.reshape(-1, *[1] * (x.dim() - 1 - axis)) if safe.numel() > 1 and axis != x.dim() - 1 else safe
        return max(float(scale), 1e-12)

    def _forward_single_step(self, x: torch.Tensor) -> torch.Tensor:
        """One cycle of signed LIF integration; returns spike * scale. The membrane
        integrates the *signed* normalized input (no relu), matching the deployed
        chip / HCM ``memb += W@s + b`` dynamics. An armed serial slot replaces
        the single-spike node with the event-serial fold (ODIN P2)."""
        safe_scale = self._safe_scale(x)
        if self._serial_fold is not None:
            return self._serial_fold.run_cycle(x, safe_scale) * safe_scale
        return self.if_node(x / safe_scale) * safe_scale

    def _spikes_and_scale(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | float]:
        from spikingjelly.activation_based import functional

        safe_scale = self._safe_scale(x)
        x_norm = x / safe_scale
        x_t = x_norm.unsqueeze(0).expand(self.T, *x_norm.shape).contiguous()
        self.if_node.step_mode = "m"
        functional.reset_net(self.if_node)
        return self.if_node(x_t), safe_scale

