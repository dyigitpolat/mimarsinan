"""The faults of a per-event core, each seeded into the plan or the executor of a run: an event at another rank, from
another neuron, step or image, a visit that reads the whole batch, a leak that needs an event, a spike that leaves a
membrane at or above the threshold, and a fan-in split over cores."""

from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterator, List

import numpy as np
import torch

from mimarsinan.certification.randomized.arms.arm import _patched
from mimarsinan.models.nn.lif_kernels import lif_fire_and_reset
from mimarsinan.models.spiking.hybrid import flow, lif_step
from mimarsinan.models.spiking.hybrid.executors import packed_cycle
from mimarsinan.models.spiking.serial import event_update, fold
from mimarsinan.models.spiking.serial.event_update import EventUpdate
from mimarsinan.models.spiking.serial.policy import SerialLIFCyclePolicy
from mimarsinan.pipelining.core import simulation_factory

Switch = contextlib.AbstractContextManager


def _rows_folded_backwards() -> Switch:
    """The fold visits the axon rows of a core in descending order."""
    return _patched(fold, "canonical_slot_order", lambda n_slots: range(n_slots - 1, -1, -1))


def _rows_placed_backwards() -> Switch:
    """The packer places the axon rows of every core in the opposite order, sources and weights together."""
    build = simulation_factory.build_hybrid_hard_core_mapping

    def reordered(*args: Any, **kwargs: Any) -> Any:
        program = build(*args, **kwargs)
        for core in (c for s in program.stages if s.hard_core_mapping is not None for c in s.hard_core_mapping.cores):
            used = int(core.axons_per_core - core.available_axons)
            grid = np.array(core.get_core_matrix(), dtype=np.float64, copy=True)
            grid[:used] = grid[:used][::-1].copy()
            core.core_matrix = grid
            core.axon_sources[:used] = list(core.axon_sources[:used])[::-1]
            core._axon_source_spans = None
        return program

    return _patched(simulation_factory, "build_hybrid_hard_core_mapping", reordered)


def _events_of_the_neighbouring_neuron() -> Switch:
    """Every axon row receives the events of the source that the row beside it reads."""
    build = packed_cycle.build_packed_stage

    def shifted(seg: dict, device: torch.device) -> Any:
        packed = build(seg, device)
        for bucket in packed.buckets:
            bucket.inp_src = None if bucket.inp_src is None else bucket.inp_src.roll(1)
            bucket.buf_src = None if bucket.buf_src is None else bucket.buf_src.roll(1)
        return packed

    return _patched(packed_cycle, "build_packed_stage", shifted)


def _stage_input_a_step_late() -> Switch:
    """Every stage input arrives one step after its own, its last step first."""
    run = lif_step.run_neural_segment_packed
    return _patched(lif_step, "run_neural_segment_packed",
                    lambda executor, train, **settings: run(executor, train.roll(1, 0), **settings))


def _events_of_the_neighbouring_image() -> Switch:
    """The neurons of an image receive the events of the image beside it."""
    advance = SerialLIFCyclePolicy.advance_events
    return _patched(SerialLIFCyclePolicy, "advance_events",
                    lambda self, state, weight, events, threshold, **settings: advance(
                        self, state, weight, events.roll(1, 0), threshold, **settings))


def _visits_of_the_whole_batch() -> Switch:
    """A visit adds an event to every image as soon as one image has it."""
    def axon(self, memb, counts, weight, events, visits):
        for occurrence in range(int(visits)):
            self._event(memb, counts, weight * (events > occurrence).any(dim=0, keepdim=True).to(memb.dtype))

    return _patched(EventUpdate, "axon", axon)


@contextlib.contextmanager
def _leak_only_after_an_event() -> Iterator[None]:
    """A neuron leaks only in a step in which its core receives an event."""
    visits, end = EventUpdate.visits, EventUpdate.end

    def noted(self, events):
        self.active = events.amax(dim=-1, keepdim=True) > 0
        return visits(self, events)

    def leaking(self, memb, counts):
        held = memb.clone()
        end(self, memb, counts)
        memb.copy_(torch.where(self.active, memb, held))

    with _patched(EventUpdate, "visits", noted), _patched(EventUpdate, "end", leaking):
        yield


def _surplus_kept_by_a_spike() -> Switch:
    """A spike subtracts the threshold, so a membrane of twice the threshold spikes again at an event of another neuron
    or of another image."""
    def subtractive(memb, threshold, *, firing_mode, **settings):
        return lif_fire_and_reset(memb, threshold, firing_mode="Default", **settings)

    return _patched(event_update, "lif_fire_and_reset", subtractive)


@contextlib.contextmanager
def _split_fan_in_unrefused() -> Iterator[None]:
    """The refusal of a split fan-in off: every core of the split holds a membrane of its own, tests its share of the
    events, and the neuron's spikes are the sum of the shares'."""
    build, policy_of = packed_cycle.build_packed_stage, lif_step.cycle_neuron_policy
    shares: Dict[int, List[List[int]]] = {}
    kept: List[Any] = []

    def recorded(seg: dict, device: torch.device) -> Any:
        packed = build(seg, device)
        kept.append(packed)   # keeps every keyed weight tensor alive, so no identity is used twice
        for bucket in packed.buckets:
            shares[id(bucket.weights)] = [
                list(getattr(seg["cores"][i], "fused_component_axons", None) or [bucket.n_axons])
                for i in bucket.core_indices]
        return packed

    class Shares(SerialLIFCyclePolicy):
        def advance_events(self, state, weight, events, threshold, **settings):
            held = self.__dict__.setdefault("membranes", {})
            widths = shares.get(id(weight), [[int(weight.shape[-1])]] * int(weight.shape[0]))
            bias, total = settings.pop("hw_bias"), torch.zeros_like(state["memb"])
            for j in range(max(map(len, widths))):
                mine = torch.zeros_like(weight)
                for g, parts in enumerate(widths):
                    lo = sum(parts[:j])
                    mine[g, :, lo:lo + sum(parts[j:j + 1])] = weight[g, :, lo:lo + sum(parts[j:j + 1])]
                memb = state["memb"] if j == 0 else held.setdefault((id(weight), j), torch.zeros_like(state["memb"]))
                total += super().advance_events({"memb": memb}, mine, events, threshold,
                                                hw_bias=bias if j == 0 else None, **settings)
            return total

    def split(*args: Any, soma_law: Any, **kwargs: Any) -> Any:
        policy = policy_of(*args, soma_law=soma_law, **kwargs)
        return Shares(soma_law, integer_lattice=bool(getattr(policy, "integer_lattice", False)))

    with _patched(packed_cycle, "build_packed_stage", recorded), _patched(lif_step, "cycle_neuron_policy", split), \
            _patched(flow, "require_serial_deployment_admissible", lambda *_args, **_kwargs: None):
        yield
