"""The card realization's pass-time law: device cycles of one pass from what its stimulus asks of the sequencer.

A pass's stimulus (``odin_deployment_bundle.pass_stimulus_tokens``) is a CLEAR prefix, then per cycle a TAG, the
AER deliveries (spikes, and the time reference where the wording emits one) and a WAIT of the declared barrier,
then END. The kernel spends, per kind:

- each delivered input event: one sweep of the core's physical neurons plus a fixed delivery cost;
- each output spike the core emits: a fixed capture cost;
- each CLEAR write: the write port's cost (one SPI transaction on the published core);
- the WAIT barrier: exactly its declared cycles;
- per time step: the TAG and WAIT handling;
- per pass: the remaining constant ops;
- a pass that streams its program (as run): the core's programming run.

The constants are measured, not fitted to the points they are tested on: they were solved once on the TCAD card
plan's session-3 records (Slurm 71348 and 71352, 7,680 resident passes of the published core and 3,840 of the
widened core, every pass reproduced to the cycle with integer constants), and the law then predicted 26,304 later
passes on other bitstreams, bundles and core splits to the cycle (strengthening campaign, card_existing,
2026-12-10). The published core's CLEAR write cost equals its programming run's cost per SPI write (6,345,255
cycles over 36,864 writes). The widened core's CLEAR always writes all of its physical neurons, so its CLEAR and
its per-pass ops are one term. The published core's per-time-step cost (12 cycles) was invisible in the
calibration records, which all had 18 time steps: a network at S = 8 (10 steps) measured 96 cycles under the law
on every pass, which identifies it, and a network at S = 4 (6 steps), predicted from its bundles before it ran,
matched on all 3,072 passes. The widened core's per-pass constant is measured at 19 time steps only and refuses
another window.

The locked timing model it replaces priced every stimulus word as a third of an event: that turns the CLEAR
prefix and the control words into phantom sweeps (up to +381% on the widened core's resident passes) and omits
the output spikes and the per-event delivery cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

#: The stimulus grammar's op codes (``odin_deployment_bundle``: OP_END, OP_AER, OP_WAIT, OP_TAG) and the words each
#: op occupies after the CLEAR prefix.
OP_END, OP_AER, OP_WAIT, OP_TAG = 0, 3, 4, 5
CLEAR_WRITE_WORDS = 4


class PassTimeLawError(ValueError):
    """A stimulus outside the pass grammar, or a chip without a measured law."""


@dataclass(frozen=True)
class PassTimeLaw:
    """Cycles per unit of each stimulus kind, for one core realization on the card."""

    sweep_cycles: int
    per_input_event: int
    per_output_spike: int
    per_clear_write: int
    per_pass: int
    program_stream: int
    source: str
    #: Cycles per time step (TAG and WAIT handling); None where only one window was measured, which then binds.
    per_time_step: Optional[int] = None
    measured_time_steps: Optional[int] = None

    def cycles(self, *, input_events: int, output_spikes: int, clear_writes: int, barrier_cycles: int,
               time_steps: int, streams_program: bool = False) -> int:
        """Device cycles of one pass."""
        if self.per_time_step is None and int(time_steps) != int(self.measured_time_steps or -1):
            raise PassTimeLawError(
                f"this law's per-pass constant was measured at {self.measured_time_steps} time steps only; a pass "
                f"of {time_steps} needs the per-time-step cost measured on this core")
        steps = 0 if self.per_time_step is None else int(time_steps) * self.per_time_step
        return (int(input_events) * (self.sweep_cycles + self.per_input_event)
                + int(output_spikes) * self.per_output_spike
                + int(clear_writes) * self.per_clear_write
                + int(barrier_cycles) + self.per_pass + steps
                + (self.program_stream if streams_program else 0))


LAWS: Dict[str, PassTimeLaw] = {
    "odin_stock_256x256": PassTimeLaw(
        sweep_cycles=512, per_input_event=7, per_output_spike=12, per_clear_write=172, per_pass=3,
        per_time_step=12, program_stream=6_345_252,
        source="TCAD session 3 (Slurm 71348), 7,680 resident and 7,680 as-run passes at 18 time steps, residual 0; "
               "per time step from Slurm 73009 (S = 8), tested before the run on Slurm 73010 (S = 4)"),
    "odin_wide_1024x256_mb16": PassTimeLaw(
        sweep_cycles=256, per_input_event=14, per_output_spike=8, per_clear_write=0, per_pass=1_904,
        program_stream=460_558, measured_time_steps=19,
        source="TCAD session 3 (Slurm 71352), 3,840 resident passes, residual 0 cycles; the CLEAR (1,290 words, "
               "every physical neuron) is in per_pass"),
}


def law_for(chip: str) -> PassTimeLaw:
    try:
        return LAWS[str(chip)]
    except KeyError as exc:
        raise PassTimeLawError(
            f"no measured pass-time law for chip {chip!r} (measured: {sorted(LAWS)}); measure one on the card "
            f"before pricing its passes") from exc


def stimulus_census(tokens: Sequence[int], *, clear_prefix_words: int,
                    tref_word: Any = None) -> Dict[str, int]:
    """Count one pass's stimulus by kind: CLEAR words and writes, TAG, spike and TREF deliveries, WAIT, END."""
    prefix = int(clear_prefix_words)
    census = {"clear_prefix_words": prefix, "clear_writes": prefix // CLEAR_WRITE_WORDS, "tag_ops": 0,
              "aer_spikes": 0, "aer_trefs": 0, "wait_ops": 0, "wait_cycles": 0, "end_ops": 0,
              "words": len(tokens)}
    position = prefix
    while position < len(tokens):
        op = int(tokens[position])
        if op == OP_TAG:
            census["tag_ops"] += 1
            position += 2
        elif op == OP_AER:
            if tref_word is not None and int(tokens[position + 2]) == int(tref_word):
                census["aer_trefs"] += 1
            else:
                census["aer_spikes"] += 1
            position += 3
        elif op == OP_WAIT:
            census["wait_ops"] += 1
            census["wait_cycles"] += int(tokens[position + 1])
            position += 2
        elif op == OP_END:
            census["end_ops"] += 1
            position += 1
        else:
            raise PassTimeLawError(f"op {op} at word {position} is not in the pass grammar")
    return census


def pass_cycles(chip: str, census: Mapping[str, int], *, output_spikes: int,
                streams_program: bool = False) -> int:
    """Device cycles of a pass from its census and the output spikes its core emits."""
    return law_for(chip).cycles(
        input_events=int(census["aer_spikes"]) + int(census["aer_trefs"]), output_spikes=int(output_spikes),
        clear_writes=int(census["clear_writes"]), barrier_cycles=int(census["wait_cycles"]),
        time_steps=int(census["tag_ops"]), streams_program=streams_program)
