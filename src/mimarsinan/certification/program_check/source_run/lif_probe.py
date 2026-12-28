"""The per-cycle, the per-event and the gated LIF executors on source names, and the wire transcodes around them."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from mimarsinan.certification.program_check.declaration import CheckDeclaration
from mimarsinan.certification.program_check.source_run.buckets import BucketReading
from mimarsinan.certification.program_check.source_run.event_step import NamedEventStep
from mimarsinan.certification.program_check.source_run.names import RAW_INPUT, SourceNameRefusal, SourceNames, source_arrays
from mimarsinan.certification.program_check.source_run.probe import ProgramProbe
from mimarsinan.certification.program_check.view import ProgramView
from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import compute_op_owns_scale_domain
from mimarsinan.chip_simulation.membrane_leak import MembraneLeak
from mimarsinan.mapping.ir.deployment_dtype import SPIKING_ARITHMETIC
from mimarsinan.mapping.packing.executed_reads import CACHED
from mimarsinan.spiking.segment_boundary import boundary_normalization_scales

GATED, PER_CYCLE, PER_EVENT = "integrate then emit", "one compare per cycle", "one compare per event"
Channels = Callable[[int, int], Optional[Tuple[int, ...]]]


def leak_tag(leak: Optional[MembraneLeak]) -> str:
    return "none" if leak is None else leak.tag()


def executed_leak(policy: Any) -> Optional[MembraneLeak]:
    """The leak a neuron update ends a step with: a per-event policy's by its soma law, every other one's its own."""
    law = getattr(policy, "soma_law", None)
    return getattr(policy, "leak", None) if law is None else law.leak


def executed_register(policy: Any) -> Optional[Tuple[float, float]]:
    """The rails a neuron update holds its membrane between, None for the unbounded accumulator."""
    law = getattr(policy, "soma_law", None)
    return getattr(policy, "membrane_bounds", None) if law is None else law.membrane_bounds


class NamesPolicy:
    """Stands in for the neuron policy: the executor's own state slices name the neurons, no membrane is computed. A
    per-event policy runs itself, and the operations its fold calls are replaced."""

    def __init__(self, probe: "LifProbe", policy: Any) -> None:
        self.probe, self.policy = probe, policy
        self.serial = bool(getattr(policy, "serial", False))
        self.latency_gated = bool(policy.latency_gated)
        self.single_spike_io = bool(getattr(policy, "single_spike_io", False))

    def make_state(self, batch_size: int, n_neurons: int, device: Any, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        return {"memb": torch.zeros(batch_size, n_neurons, device=device, dtype=dtype),
                "index": torch.arange(n_neurons, device=device).reshape(1, -1)}

    def advance(self, state, contribution, threshold, *, thresholding_mode, output_dtype=None):
        return self.probe.advance(PER_CYCLE, state, contribution, threshold, output_dtype)

    def advance_events(self, state, weights, grouped, threshold, *, hw_bias=None, thresholding_mode=None,
                       output_dtype=None):
        """The deployment's own policy and fold run, the operations of their update replaced (``event_update``)."""
        return self.probe.advance_events(state, grouped, threshold, lambda memb: self.policy.advance_events(
            {"memb": memb}, weights, grouped, threshold, hw_bias=hw_bias, thresholding_mode=thresholding_mode,
            output_dtype=output_dtype))

    def integrate(self, state, contribution) -> None:
        self.probe.integrate(state, contribution)

    def emit(self, state, threshold, *, thresholding_mode, output_dtype=None):
        return self.probe.emit(state, threshold, output_dtype)


class LifProbe(ProgramProbe):
    """Stands in for the neuron update, the encodes and the host kernels of a LIF program."""

    def __init__(self, label: str, program: Any, view: ProgramView, deliveries: Dict[int, Any], names: SourceNames,
                 result: Any, declaration: CheckDeclaration, channels: Optional[Channels]) -> None:
        super().__init__(label, program, view, deliveries, names, result)
        self.declaration, self.channels = declaration, channels
        self.timed = declaration.timed
        self.divisors = boundary_normalization_scales(program)
        self.shifts = getattr(program, "node_output_shifts", None) or {}
        self.wire = float(1 << names.magnitude)
        self.disciplines: set = set()
        self.settings: set = set()
        #: The deployment's own neuron update and compare, for the enumeration of its kernel.
        self.policy: Tuple[Any, str] = (None, "")
        #: The half step the membrane decode of the final read removes, None where the run decodes counts alone.
        self.readout: Optional[float] = None
        self._buckets: Dict[int, BucketReading] = {}
        self._pending: Tuple[Optional[BucketReading], Optional[torch.Tensor]] = (None, None)
        self._entry: List[Tuple[int, int, int]] = []
        self._weights = torch.zeros(0)
        #: The step of a per-event core whose fold runs now.
        self._step: Optional[NamedEventStep] = None

    # -- wire transcodes -----------------------------------------------------------------------------------------------
    def _transcoded(self, node: int, index: np.ndarray, values: torch.Tensor, *, normalized: bool) -> torch.Tensor:
        """The program's divisor and shift of ``node`` on ``values``, in the executor's order; refused by name where
        they would map two names onto one value."""
        divisor, shift = (self.divisors.get(node) if normalized else None), self.shifts.get(node)
        if divisor is None and shift is None:
            return values

        def through(v: torch.Tensor) -> torch.Tensor:
            if divisor is not None:
                d = torch.as_tensor(divisor, dtype=v.dtype).reshape(-1).clamp(min=1e-12)
                v = v / (d[index] if d.numel() > 1 else d[0])
            if shift is not None:
                s = torch.as_tensor(shift, dtype=v.dtype).reshape(-1)
                v = v + (s[index] if s.numel() > 1 else s[0])
            return v

        out = through(values)
        if bool((through(values + 1.0).to(torch.float32) == out.to(torch.float32)).any()):
            raise SourceNameRefusal(f"node {node}: its wire transcode maps two source names onto one value")
        return out

    def host_wire(self, op: Any, node: int, index: np.ndarray, values: torch.Tensor) -> torch.Tensor:
        if node == RAW_INPUT:
            return values
        return self._transcoded(node, index, values, normalized=compute_op_owns_scale_domain(op))

    def host_train(self, op: Any, value: torch.Tensor, window: int) -> torch.Tensor:
        want = self.names.values(self.names.numbers(np.int64(op.id), np.arange(value.shape[1])), self.rows)
        self.compare("stage_entry", f"{self.label} host op {getattr(op, 'name', op.id)}", value.to(torch.float64), want,
                     "published train positions")
        return self.names.train(want)

    def entry_rates(self, stage: Any, rates: torch.Tensor) -> torch.Tensor:
        width = int(rates.shape[1])
        numbers = np.zeros(width, dtype=np.int64)
        want = torch.zeros_like(rates, dtype=torch.float64)
        self._entry = [] if self.unit is None else list(self.unit.slices)
        for node, offset, size in self._entry:
            index = np.arange(size)
            numbers[offset:offset + size] = self.names.numbers(np.int64(node), index)
            values = self.names.values(numbers[offset:offset + size], self.rows)
            want[:, offset:offset + size] = self._transcoded(node, index, values, normalized=True)
        self.compare("stage_entry", self.where(), rates.to(torch.float64), want, "stage input positions")
        return self.names.values(numbers, self.rows) / self.wire

    def encode(self, rates: torch.Tensor, window: int, channels: Optional[torch.Tensor]) -> torch.Tensor:
        if int(window) != self.names.window:
            self.fail("kernel_settings", self.where(), f"the encode runs {window} steps of a window of "
                      f"{self.names.window}")
        if channels is not None and self.channels is not None and self.unit is not None:
            self._check_channels(channels.tolist(), self.channels, self.deliveries[self.unit.index])
        return self.names.train(torch.round(rates.to(torch.float64) * self.wire))

    def _check_channels(self, held: List[int], channels_of: Channels, deliveries: Any) -> None:
        """Each encoded slice is rotated by its neurons' channels; a slice that takes a published train is not encoded."""
        trains = {d.node for d in deliveries if d.kind == CACHED}
        for node, offset, size in self._entry:
            want, got = channels_of(node, size), tuple(int(c) for c in held[offset:offset + size])
            if want is not None and got != want and node not in trains:
                self.fail("encode_channel", self.where(), f"node {node} is rotated by channels {list(got[:6])}, its "
                          f"neurons' channels are {list(want[:6])}")

    def _read_by_the_output_alone(self) -> np.ndarray:
        """Per program output, whether its node is a core's that no stage and no host op reads."""
        read = {node for unit in self.view.units for node, _, _ in unit.slices}
        for op in self.hosts.values():
            read |= set(np.unique(source_arrays(op.input_sources)[0]).tolist())
        nodes, _ = source_arrays(self.program.output_sources)
        return np.isin(nodes, sorted(set(self.view.placements) - read))

    def output_values(self, values: torch.Tensor) -> torch.Tensor:
        """The final read of the named counts, plus each output neuron's own membrane where the run decodes it."""
        out = values.to(SPIKING_ARITHMETIC.final_read_dtype) * float(self.names.window)
        if self.readout is not None:
            at = np.flatnonzero(self._read_by_the_output_alone())
            out[:, at] += (values[:, at] - self.readout).to(out.dtype)
        return out

    # -- the neuron update ---------------------------------------------------------------------------------------------
    def neuron_policy(self, flow: Any, seg: dict, policy: Any) -> NamesPolicy:
        self.settings.add(tuple(sorted({
            "policy": type(policy).__name__, "reset": str(getattr(policy, "firing_mode", "")),
            "lattice": bool(getattr(policy, "integer_lattice", False)),
            "register": str(executed_register(policy)), "compare": str(flow.thresholding_mode),
            "leak": leak_tag(executed_leak(policy)),
            "window": int(flow.simulation_length), "start": float(flow.lif_membrane_init),
            "carry": str(flow.pass_transfer), "dithered": bool(flow._boundary_config.phase_dither),
            "trains": bool(flow._boundary_config.use_cycle_accurate_trains),
            "decode": f"membrane, half step {flow.membrane_readout_half_step}" if flow.membrane_readout else "counts",
        }.items())))
        self.policy = (policy, str(flow.thresholding_mode))
        self.readout = (0.5 if flow.membrane_readout_half_step else 0.0) if flow.membrane_readout else None
        return NamesPolicy(self, policy)

    def core_reads(self, bucket: Any, reads: torch.Tensor) -> None:
        held = self._buckets.get(int(bucket.neuron_start))
        if held is None:
            cores = [int(c) for c in bucket.core_indices]
            held = BucketReading([self.visit(c) for c in cores], cores, (int(bucket.n_axons), int(bucket.n_neurons)),
                                 self.names, self.rows,
                                 lambda rule, g, detail: self.fail(rule, self.where(cores[g]), detail))
            self._buckets[int(bucket.neuron_start)] = held
            self.counts["reads"] += int(held.named.sum())
            self.result.checked += int(held.named.sum())
        self._pending = (held, reads)
        self._weights = bucket.weights

    def _bucket(self, state: Dict[str, torch.Tensor]) -> BucketReading:
        start = int(state["index"][0, 0])
        held = self._buckets.get(start)
        if held is None or int(state["index"].shape[1]) != held.columns[0].numel():
            raise SourceNameRefusal(f"{self.where()}: the executor updates neurons from {start} on, which are no "
                                    "bucket it gathered")
        return held

    def _start(self, held: BucketReading, state: Dict[str, torch.Tensor]) -> None:
        if not held.checked_kernel:
            held.check_kernel(self._weights, state["memb"].to(torch.float64), float(self.declaration.membrane_init))

    def _fires(self, held: BucketReading) -> torch.Tensor:
        """The names of the outputs of the bucket's next step ``(rows, neurons)``."""
        named = held.columns.reshape(held.columns.shape[0], -1)
        return named + self.names.step(held.updates) * (named != 0)

    def _close_step(self, held: BucketReading, state: Dict[str, torch.Tensor]) -> None:
        held.updates += 1
        if held.updates == self.names.window:  # what a membrane decode reads: the neuron's name in threshold units
            state["memb"].copy_(held.columns.reshape(held.columns.shape[0], -1) * held.threshold.reshape(-1))

    def _spikes(self, held: BucketReading, state: Dict[str, torch.Tensor], dtype: Optional[torch.dtype]) -> torch.Tensor:
        out = self._fires(held)
        self._close_step(held, state)
        return out if dtype is None else out.to(dtype)

    def advance(self, discipline: str, state, contribution, threshold, dtype) -> torch.Tensor:
        self.disciplines.add(discipline)
        held, (seen, reads) = self._bucket(state), self._pending
        self._start(held, state)
        if seen is not held or reads is None:
            self.fail("delivered_name", self.where(), "a neuron update does not follow its own bucket's gather")
        elif held.updates < self.names.window:
            held.check_step(reads)
            held.check_charge(reads, contribution, every_cycle=True)
        held.check_threshold(threshold)
        return self._spikes(held, state, dtype)

    def advance_events(self, state, reads, threshold, fold: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """One step of a per-event bucket: ``fold`` runs on the bucket's membranes, which hold a name of the step that
        left them, and calls the operations of ``NamedEventStep``."""
        self.disciplines.add(PER_EVENT)
        held, (seen, gathered) = self._bucket(state), self._pending
        self._start(held, state)
        if seen is not held or gathered is None or not torch.equal(gathered, reads):
            self.fail("delivered_name", self.where(), "a neuron update does not follow its own bucket's gather")
        elif held.updates < self.names.window:
            held.check_step(reads)
        held.check_threshold(threshold)
        memb, fires = state["memb"], self._fires(held)
        held.left = memb.clone() if held.left is None else held.left
        self._step = step = NamedEventStep(held, reads, memb, fires)
        out = fold(memb)
        self._step = None
        step.close()
        memb.copy_(fires + 1.0)
        self._close_step(held, state)
        held.left = memb.clone()
        return out

    def event_update(self, update: Any) -> NamedEventStep:
        if self._step is None:
            raise SourceNameRefusal(f"{self.where()}: a fold runs outside a neuron update of the executor")
        return self._step.standing_in_for(update)

    def integrate(self, state, contribution) -> None:
        self.disciplines.add(GATED)
        held, (seen, reads) = self._bucket(state), self._pending
        self._start(held, state)
        if seen is not held or reads is None or not held.window_open:
            self.fail("window_train", self.where(), "a charge enters outside its bucket's integration window")
            return
        held.check_arrivals(reads)
        held.check_charge(reads, contribution, every_cycle=False)

    def emit(self, state, threshold, dtype) -> torch.Tensor:
        held = self._bucket(state)
        if held.window_open:
            held.close_window()
        held.check_threshold(threshold)
        return self._spikes(held, state, dtype)

    def end_stage(self) -> None:
        for held in self._buckets.values():
            if held.updates != self.names.window:
                self.fail("neuron_window", self.where(held.cores[0]), f"its neurons are updated {held.updates} times in "
                          f"a window of {self.names.window}")
        self._buckets, self._pending = {}, (None, None)
        super().end_stage()
