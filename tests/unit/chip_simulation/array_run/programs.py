"""Programs of the array executor's tests: one lane-fused residual network, built with one written copy of each kernel
(position multiplexing), with one copy per position (unrolled), with layer copies and as a batch pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor
from mimarsinan.mapping.support.quantizer_state import perceptron_fx_names

from unit.chip_simulation.value_run.integer_programs import integer_inputs
from unit.mapping.lanes.lane_programs import build_lane_program, lane_platform, write_state
from unit.mapping.pipelined_multiplexing import vehicles as V

#: The plans of the network by name (on 2 and 4 cores a batch rewrites the kernels, on 8 they stay loaded): (pipelined passes, cores, the other capabilities).
PLANS = {
    "one copy, few cores": (False, 2, {}),
    "one copy, pipelined": (True, 4, {}),
    "one copy, loaded once": (True, 8, {}),
    "layer copies": (True, 8, {"layer_replication": True}),
    "unrolled, one pass": (False, 4096, {"position_multiplexing": None, "allow_scheduling": False}),
    "unrolled, many passes": (False, 24, {"position_multiplexing": None}),
    "batch pipeline": (True, 8, {"batch_pipeline_slots": 2, "carry_input_slots": 2}),
}

#: The step of a signed network's input grid (exact in binary).
STEP = 0.25


def network():
    return V.lane_program("block")


def signed_network(folder: Path, zero_code: float, adc_bits: int = 40):
    """The same network with its input on a 4-bit grid of value 0 at ``zero_code`` steps (a signed image)."""
    platform = lane_platform(["L", "E"], activation_bits=4, readout_law={**V.LAW, "adc_bits": adc_bits})

    def declare(flow, entries, grids, perceptrons, quantizers, lanes):
        name = {id(p): n for n, p in perceptron_fx_names(flow.get_mapper_repr()).items()}[id(entries[0])]
        entry = {"scale": 15 * STEP, "codes": [0, 15], "offset": zero_code * STEP, "rounding": "nearest"}
        platform["quantizer_state"] = write_state(Path(folder) / f"state_{zero_code}_{adc_bits}.json",
                                                  {name: {"entry": entry}})

    return build_lane_program(V.residual_block_net(), (3, 8, 8), num_classes=10, platform=platform, weight_bits=4,
                              max_axons=256, max_neurons=64, hardware_bias=True, state_hook=declare)


def plan(program, name: str) -> Any:
    pipelined, count, kwargs = PLANS[name]
    return V.build(program.ir, V.cores(count), pipelined or None, **kwargs)


def inputs(program, count: int = 6) -> torch.Tensor:
    return integer_inputs(program, count).double()


def outputs(mapping, x, **kwargs) -> torch.Tensor:
    run = {k: kwargs.pop(k) for k in ("deployment", "batch", "chunk") if k in kwargs}
    return ArrayExecutor(mapping, device="cpu", **kwargs).run(x, **run)


def bank_regions(mapping) -> List[tuple]:
    """Every written region of a shared kernel, counted from the packed program alone: (loading stage, loaded core,
    offsets), as the plan check's own script counts them."""
    writes, head = set(), None
    for index, stage in enumerate(mapping.stages):
        if stage.kind != "neural":
            continue
        resident = bool(stage.schedule_weights_resident)
        head = head if resident else index
        ordinals = getattr(stage, "schedule_core_ordinals", None)
        for i, placements in enumerate(stage.hard_core_mapping.soft_core_placements_per_hard_core):
            core = int(ordinals[i]) if ordinals is not None and resident else i
            writes |= {(head, core, int(p["axon_offset"]), int(p["neuron_offset"])) for p in placements
                       if p.get("weight_bank_id") is not None}
    return sorted(writes)
