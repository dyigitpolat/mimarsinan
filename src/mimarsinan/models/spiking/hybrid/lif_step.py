"""Hybrid mapping rate-coded LIF segment execution."""

from __future__ import annotations

from typing import Dict

import torch

from mimarsinan.chip_simulation.names_seam import armed_names_run
from mimarsinan.chip_simulation.recording.spike_recorder import SegmentSpikeRecord
from mimarsinan.mapping.latency.chip import ChipLatency
from mimarsinan.mapping.latency.cycle_windows import (
    NOT_ARMED, carried_window_gaps, core_window_gaps, require_cycle_windows)
from mimarsinan.mapping.packing.pass_timing import carried_nodes, replay_delays
from mimarsinan.models.spiking.hybrid.executors.carry_record import (
    record_reference_carry, require_carry_capable)
from mimarsinan.mapping.packing.hybrid_hardcore_mapping import HybridStage
from mimarsinan.models.spiking.cycle_policy import cycle_neuron_policy, precharge_lif_states
from mimarsinan.models.spiking.hybrid.executors import integrates_then_emits, run_neural_segment_packed
from mimarsinan.models.spiking.hybrid.executors.gated_reference import run_integrate_then_emit
from mimarsinan.models.spiking.hybrid.executors.reference_loop import (
    accumulate_output_spans, allocate_record_rasters, allocate_record_tensors,
    append_core_spike_counts, build_cycle_activity_plan, fill_core_inputs)
from mimarsinan.models.spiking.hybrid.executors.single_spike import (
    single_spike_output_step)
from mimarsinan.models.spiking.hybrid.host import HybridFlowHost
from mimarsinan.models.spiking.hybrid.membrane_readout import stash_membrane_readout_correction
from mimarsinan.models.spiking.spiking_config import COMPUTE_DTYPE


class HybridLifStepMixin(HybridFlowHost):
    """Rate-coded neural segments and LIF hybrid forward."""

    def _run_neural_segment_rate(
        self,
        stage: HybridStage,
        *,
        input_spike_train: torch.Tensor,
        recorder_seg: SegmentSpikeRecord | None = None,
        readout_corrections: Dict[int, torch.Tensor] | None = None,
        output_train: list | None = None,
    ) -> torch.Tensor:
        """Rate-coded segment: returns raw clamp spike counts ``(B, out_dim)`` —
        the currency parity gathers read. The [C2] membrane term goes into
        ``readout_corrections`` (never the counts) for the logits decode."""
        mapping = stage.hard_core_mapping
        assert mapping is not None

        T = self.simulation_length
        assert input_spike_train.shape[0] == T

        batch_size = input_spike_train.shape[1]
        device = input_spike_train.device
        input_size = input_spike_train.shape[2]
        recording = recorder_seg is not None
        if recording:
            assert batch_size == 1, "Spike recording requires batch_size == 1"

        seg = self._get_segment_tensors(stage, device)
        # Memoized with the segment tensors: calculate() is idempotent (fixed
        # point over core latencies) and the mapping does not change per forward.
        latency = seg.get("latency")
        if latency is None:
            latency = int(ChipLatency(mapping).calculate())
            seg["latency"] = latency
        cycles = int(latency) + T
        cores = seg["cores"]
        output_sources = seg["output_sources"]
        axon_spans = seg["axon_spans"]
        axon_fill_plans = seg["axon_fill_plans"]
        output_spans = seg["output_spans"]
        core_params = seg["core_params"]
        thresholds = seg["thresholds"]
        hw_biases = seg["hw_biases"]

        buffers = [
            torch.zeros(batch_size, max(int(c.neurons_per_core - c.available_neurons), 1),
                        device=device, dtype=COMPUTE_DTYPE) for c in cores]
        policy = cycle_neuron_policy(
            self.spiking_mode, self.ttfs_cycle_schedule, self.firing_mode,
            integer_lattice=bool(
                getattr(self, "membrane_integer_lattice", False)
            ),
            soma_law=self.soma_law,
        )
        names = armed_names_run()
        if names is not None:
            policy = names.neuron_policy(self, seg, policy)
        # [U-LIF2 W9] integrate then emit runs on its executor of record, the gated cycle-level executor (its closed
        # form only by name); a raster it owes a later pass or a recorder is refused, as before.
        gated = integrates_then_emits(self)
        if output_train is not None:
            # capable= must describe the EXECUTED path: integrate then emit records no raster; the packed executor
            # AND the reference loop below (single-spike latch included, [U1 W3]) both do.
            require_carry_capable(stage, packed=not gated)
        if gated:
            return run_integrate_then_emit(
                self, input_spike_train, seg=seg, stage=stage, T=T, batch_size=batch_size, device=device,
                policy=policy, recorder_seg=recorder_seg, readout_corrections=readout_corrections)
        neuron_states = [
            policy.make_state(
                batch_size, max(int(c.neurons_per_core - c.available_neurons), 1),
                device, COMPUTE_DTYPE) for c in cores]
        precharge_lif_states(neuron_states, thresholds, getattr(self, "lif_membrane_init", 0.0))

        output_counts = torch.zeros(batch_size, len(output_sources), device=device, dtype=COMPUTE_DTYPE)

        zeros_in = torch.zeros(batch_size, input_size, device=device, dtype=COMPUTE_DTYPE)
        input_signals = [
            torch.zeros(batch_size, max(int(c.axons_per_core - c.available_axons), 1),
                        device=device, dtype=COMPUTE_DTYPE) for c in cores]

        record_in_t, record_out_t = (
            allocate_record_tensors(cores, device) if recording else (None, None))
        # The rhythm is only load-bearing where a cycle may emit more than
        # one spike; every other law's count IS the complete record.
        record_raster_t = (
            allocate_record_rasters(cores, T, device)
            if recording and self.soma_law.is_per_event else None)

        input_spike_train = input_spike_train.to(COMPUTE_DTYPE)
        latency_gated = policy.latency_gated
        single_spike = getattr(policy, "single_spike_io", False)

        # [U-TGAUGE5] the window rule at the per-cycle executors below (packed and reference loop), once per segment
        # cache fill: each core reads its producer cores' buffers of the previous cycle, and a pass an earlier pass's
        # carried slice at its delivery delay (a level unit reads counts: no carried slice), so a stage reading a live
        # producer of its fused segment at a latency gap other than one is refused by name before a cycle folds.
        # [composed head, w-3] It sits after U-LIF2's integrate-then-emit dispatch above: the gate by depth integrates
        # every arrival from the stage's start, so no window rule applies there.
        if not seg.get("windows_read"):
            carried = carried_nodes(self.hybrid_mapping.stages, stage)
            delays = {k: d for k, d in replay_delays(stage).items() if int(stage.input_map[k].node_id) in carried}
            require_cycle_windows(core_window_gaps(mapping) + carried_window_gaps(mapping, stage.input_map, delays),
                                  where=f"stage {stage.name!r}", cause=NOT_ARMED)
            seg["windows_read"] = True

        # [cert-plan W1] stage-flat executor: same policy physics, batched
        # charge layout; recording/single-spike paths keep the per-core
        # reference loop below (byte-stable records, latch decode).
        if (not single_spike and not recording and latency_gated
                and getattr(self, "use_packed_cycle_executor", True)):
            return run_neural_segment_packed(
                self, input_spike_train, seg=seg, stage=stage, T=T,
                batch_size=batch_size, device=device, policy=policy,
                readout_corrections=readout_corrections,
                output_train=output_train)

        if single_spike:
            shifted = torch.zeros_like(input_spike_train)
            shifted[1:] = input_spike_train[:-1]
            input_spike_train = (input_spike_train - shifted).clamp_min_(0.0)

        out_arrival = (torch.zeros(batch_size, len(output_sources),
                                   device=device, dtype=COMPUTE_DTYPE)
                       if single_spike else None)

        reference_carry = None
        if output_train is not None:
            reference_carry = torch.zeros(
                T, batch_size, len(output_sources),
                device=device, dtype=COMPUTE_DTYPE)

        core_latencies = [int(c.latency or 0) for c in cores]
        stepable = [i for i, c in enumerate(cores) if c.latency is not None]
        active_by_cycle, fill_by_cycle = build_cycle_activity_plan(
            seg, cores=cores, stepable=stepable, cycles=cycles, T=T,
            latency_gated=latency_gated)

        for cycle in range(cycles):
            input_spikes = input_spike_train[cycle] if cycle < T else zeros_in

            fill_core_inputs(
                self, fill_by_cycle[cycle], input_signals=input_signals,
                input_spike_train=input_spike_train, zeros_in=zeros_in,
                buffers=buffers, plans=axon_fill_plans,
                core_latencies=core_latencies, cycle=cycle, T=T,
                single_spike=single_spike)

            for core_idx in active_by_cycle[cycle]:
                buffers[core_idx] = policy.step(
                    neuron_states[core_idx],
                    core_params[core_idx],
                    input_signals[core_idx],
                    thresholds[core_idx],
                    hw_bias=hw_biases[core_idx],
                    thresholding_mode=self.thresholding_mode,
                    output_dtype=COMPUTE_DTYPE,
                )

                if record_in_t is not None and record_out_t is not None:
                    record_in_t[core_idx] += input_signals[core_idx][0].to(torch.int64)
                    fired = buffers[core_idx][0].to(torch.int64).detach()
                    record_out_t[core_idx] += fired
                    if record_raster_t is not None:
                        local = cycle - core_latencies[core_idx]
                        if 0 <= local < T:
                            record_raster_t[core_idx][local] = fired

            if reference_carry is not None:
                record_reference_carry(
                    reference_carry, output_spans, cores, cycle=cycle,
                    buffers=buffers, input_spikes=input_spikes, T=T)

            if single_spike:
                assert out_arrival is not None
                single_spike_output_step(
                    output_counts, out_arrival, output_spans, cores,
                    cycle=cycle, T=T, buffers=buffers, input_spikes=input_spikes)
                continue

            accumulate_output_spans(
                output_counts, output_spans, cores, cycle=cycle, T=T,
                buffers=buffers, input_spikes=input_spikes)

        if output_train is not None:
            output_train.append(reference_carry)

        stash_membrane_readout_correction(
            self,
            seg=seg,
            stage=stage,
            output_counts=output_counts,
            output_spans=output_spans,
            neuron_states=neuron_states,
            thresholds=thresholds,
            single_spike=single_spike,
            readout_corrections=readout_corrections,
        )

        if recorder_seg is not None:
            assert record_in_t is not None and record_out_t is not None
            append_core_spike_counts(
                recorder_seg, cores, axon_spans=axon_spans,
                record_in_t=record_in_t, record_out_t=record_out_t,
                record_raster_t=record_raster_t)

        return output_counts

    def _apply_input_shifts(self, input_map, seg_input_rates: torch.Tensor) -> torch.Tensor:
        """Add the Round-2a per-producer-channel positive shift before the [0,1] clamp.

        Keyed by producer ``node_id`` in ``hybrid_mapping.node_output_shifts`` (empty
        ⇒ identity); value-preserving because the consumer bias is pre-corrected (B'=B−W·s).
        """
        shifts = getattr(self.hybrid_mapping, "node_output_shifts", None)
        if not shifts:
            return seg_input_rates
        out = seg_input_rates
        cloned = False
        for s in input_map:
            shift = shifts.get(int(s.node_id))
            if shift is None:
                continue
            if not cloned:
                out = out.clone()
                cloned = True
            sh = torch.as_tensor(shift, dtype=out.dtype, device=out.device).reshape(-1)
            out[:, s.offset : s.offset + s.size] += sh[: s.size]
        return out
