"""The faults of a membrane leak, each seeded into the executor of a leaking run."""

from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterator, List, Optional

import torch

from mimarsinan.certification.randomized.arms.arm import _patched
from mimarsinan.models.nn.lif_kernels import lif_fire_and_reset
from mimarsinan.models.spiking import cycle_policy
from mimarsinan.models.spiking.cycle_policy import LIFCyclePolicy
from mimarsinan.models.spiking.hybrid import lif_step
from mimarsinan.models.spiking.hybrid.executors import packed_cycle
from mimarsinan.models.spiking.membrane_leak import apply_membrane_leak


def _leak_before_the_comparison() -> contextlib.AbstractContextManager:
    """The leak between the integration and the comparison, instead of after the reset."""
    def advance(memb, contribution, threshold, *, leak=None, **settings):
        memb += contribution
        if leak is not None:
            apply_membrane_leak(memb, leak)
        return lif_fire_and_reset(memb, threshold, **{k: settings[k] for k in (
            "thresholding_mode", "firing_mode", "output_dtype")})

    return _patched(cycle_policy, "lif_core_advance", advance)


class _MemberCorePolicy:
    """Every member core of a fused core holds and leaks its own membrane; the comparison reads their sum."""

    latency_gated, single_spike_io, serial = True, False, True

    def __init__(self, policy: LIFCyclePolicy, members: Dict[int, List[Optional[List[int]]]], most: int) -> None:
        self.policy, self.members, self.most = policy, members, most

    def make_state(self, batch_size: int, n_neurons: int, device: Any, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        return {**self.policy.make_state(batch_size, n_neurons, device, dtype),
                "parts": torch.zeros(batch_size, n_neurons, self.most, device=device, dtype=dtype)}

    def advance_events(self, state, weights, grouped, threshold, *, hw_bias, thresholding_mode, output_dtype=None):
        groups, neurons, rows = weights.shape
        parts = state["parts"].view(grouped.shape[0], groups, neurons, self.most)
        for g, axons in enumerate(self.members[id(weights)]):
            start = 0
            for j, width in enumerate(axons or [rows]):
                stop = min(start + int(width), rows)
                parts[:, g, :, j] += grouped[:, g, start:stop] @ weights[g][:, start:stop].T
                start = stop
        if hw_bias is not None:
            parts[..., 0] += hw_bias
        whole = parts.sum(dim=-1)
        before = whole.clone()
        fired = lif_fire_and_reset(whole, threshold, thresholding_mode=thresholding_mode,
                                   firing_mode=self.policy.firing_mode, output_dtype=output_dtype)
        parts[..., 0] += whole - before
        if self.policy.leak is not None:
            apply_membrane_leak(parts, self.policy.leak)
        return fired.reshape(grouped.shape[0], -1)


@contextlib.contextmanager
def _leak_per_member_core() -> Iterator[None]:
    """Each physical core of a split fan-in leaks its own partial sum (``fused_component_axons`` names its rows)."""
    build, policy_of = packed_cycle.build_packed_stage, lif_step.cycle_neuron_policy
    members: Dict[int, List[Optional[List[int]]]] = {}
    held: List[Any] = []

    def recorded(seg, device):
        packed = build(seg, device)
        held.append(packed)  # keeps every keyed weight tensor alive, so no identity is used twice
        for bucket in packed.buckets:
            members[id(bucket.weights)] = [getattr(seg["cores"][i], "fused_component_axons", None)
                                           for i in bucket.core_indices]
        return packed

    def split(*args, **kwargs):
        policy = policy_of(*args, **kwargs)
        assert isinstance(policy, LIFCyclePolicy), "a split fan-in runs on per-cycle cores only"
        return _MemberCorePolicy(policy, members, most=16)

    with _patched(packed_cycle, "build_packed_stage", recorded), _patched(lif_step, "cycle_neuron_policy", split):
        yield


def _membrane_kept_between_windows() -> contextlib.AbstractContextManager:
    """A run of a stage starts from the membranes the stage before it left, instead of the declared reset state."""
    make_state = LIFCyclePolicy.make_state
    last: Dict[str, torch.Tensor] = {}

    def kept(self, batch_size, n_neurons, device, dtype):
        state = make_state(self, batch_size, n_neurons, device, dtype)
        if "memb" in last:
            rows, cols = (min(a, b) for a, b in zip(last["memb"].shape, state["memb"].shape))
            state["memb"][:rows, :cols] = last["memb"][:rows, :cols]
        last["memb"] = state["memb"]
        return state

    return _patched(LIFCyclePolicy, "make_state", kept)
