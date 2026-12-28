"""The declared kernels of the covered executors, by the function whose code applies an operation to a value, and the
sites where a value becomes a Python number.

Everything an executor does to a value outside these sites must be a copy (``recorder.MOVES``). A site of
``NUMBER_SITES`` turns a value into a Python number only to refuse the run by name or to print a notice, so no input
takes another path through the executor. A host op's kernel is the host library's: it is one function of its gathered
input, evaluated one sample at a time where the program declares it."""

from __future__ import annotations

from typing import Dict, FrozenSet, Tuple

Site = Tuple[str, str]
ANY: FrozenSet[str] = frozenset({"*"})


def _ops(*names: str) -> FrozenSet[str]:
    return frozenset(names)


_LAW = "models/nn/activations/integer_law.py"
_CORE_STEP = "models/spiking/lif_core_step.py"
_FIRE = "models/nn/lif_kernels.py"
_EVENT = "models/spiking/serial/event_update.py"
_COMB = "chip_simulation/recording/spike_modes.py"
_BOUNDARY = "spiking/segment_boundary.py"
_SEGMENT_OPS = _ops("bmm", "mm", "add", "add_", "sum", "mul")

#: ``(module, function)`` to the operations its code may apply to a value: the neuron update, the integer law, the grids
#: and the wire transcodes. ``*``: a module or a function that is a kernel as a whole.
KERNEL_SITES: Dict[Site, FrozenSet[str]] = {
    (_LAW, "*"): ANY,
    ("chip_simulation/value_run/value_law.py", "run_core_law"): ANY,
    ("chip_simulation/value_run/value_law.py", "per_sample_product"): _ops("bmm"),
    ("models/nn/activations/value_quantizer.py", "*"): ANY,
    (_CORE_STEP, "*"): ANY,
    ("models/spiking/membrane_leak.py", "apply_membrane_leak"): ANY,
    (_FIRE, "lif_fire_and_reset"): ANY,
    (_FIRE, "snap_membrane_to_lattice"): ANY,
    (_FIRE, "enforce_membrane_rails"): ANY,
    (_EVENT, "*"): ANY,
    ("models/spiking/hybrid/executors/packed_cycle.py", "run_neural_segment_packed"): _SEGMENT_OPS,
    ("models/spiking/hybrid/executors/gated_window.py", "run_neural_segment_gated"): _SEGMENT_OPS,
    (_COMB, "*"): ANY,
    ("spiking/spike_trains.py", "uniform_comb_operands"): _ops("clamp"),
    ("spiking/spike_trains.py", "rates_to_spike_train"): _ops("clamp"),
    ("spiking/compute_boundary.py", "normalize_boundary_value"): _ops("div", "clamp"),
    (_BOUNDARY, "normalize_boundary_slices_torch"): _ops("div_"),
    (_BOUNDARY, "decode_segment_output_torch"): _ops("div"),
    (_BOUNDARY, "warn_once_lossy_negative_clamp"): _ops("min"),
    ("chip_simulation/hybrid_run/input_shifts.py", "compute_input_state_with_shifts"): _ops("add"),
    ("chip_simulation/hybrid_run/host_compute.py", "evaluate_gathered_host_op"): _ops("mul", "div"),
    ("models/spiking/hybrid/lif_step.py", "_apply_input_shifts"): _ops("add_"),
    ("models/spiking/hybrid/rate_forward.py", "_on_neural_rate"): _ops("clamp"),
    ("models/spiking/hybrid/rate_forward.py", "_forward_rate"): _ops("mul"),
    ("models/spiking/hybrid/carry.py", "replay_raster"): _ops("mul"),
    ("models/spiking/hybrid/membrane_readout.py", "accumulate_membrane_correction"): _ops("div", "sub", "add_"),
    ("models/spiking/hybrid/membrane_readout.py", "apply_membrane_corrections_to_logits"): _ops("add_"),
}

#: The one function that runs a host op's kernel; every operation below it is the host library's.
HOST_KERNEL: Site = ("mapping/ir/types.py", "_evaluate")

#: Sites that turn a value into a Python number, and what the number decides.
NUMBER_SITES: Dict[Site, str] = {
    (_LAW, "grid_codes"): "refuses an input off its declared grid",
    (_LAW, "integral_accumulator"): "refuses an accumulator that is no integer",
    (_FIRE, "enforce_membrane_rails"): "refuses a membrane at a rail of its register",
    (_BOUNDARY, "warn_once_lossy_negative_clamp"): "prints a notice",
    (_EVENT, "require_event_counts"): "refuses events that are no counts",
    (_EVENT, "require_carried_counts"): "refuses a count past the ceiling of the wire",
}

#: Sites whose number only says how often a kernel repeats one block. The ``kernels`` condition runs the kernel once for
#: every number the program can reach and compares the blocks, so no value takes another path through the executor.
REPEAT_SITES: Dict[Site, str] = {
    (_EVENT, "axon"): "the visits of one axon row in one step: the most events that an image has on it",
}


def declared(module: str, function: str, operation: str) -> bool:
    """Whether ``operation`` on a value is a declared kernel's at this site."""
    for site in ((module, function), (module, "*")):
        held = KERNEL_SITES.get(site)
        if held is not None and (held is ANY or operation in held):
            return True
    return False
