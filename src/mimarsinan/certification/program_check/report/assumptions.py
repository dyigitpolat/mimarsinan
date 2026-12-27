"""What a verdict rests on: the clauses on executor and builder code it assumes until a condition of the check
establishes them (``ASSUMED``), and what every verdict trusts (``TRUSTED``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

T1, P2 = "theorem1", "proposition2"
ASSUMED_EXECUTOR, ASSUMED_REFERENCE = "assumed_executor", "assumed_reference"
#: When an assumption is listed: always, only where the verdict is against the IR at unbounded geometry, only under a
#: phase-dithered encode, only with operand banks, only where cores carry readout laws, or only under a membrane leak.
ALWAYS, UNBOUNDED_LISTED, DITHERED_LISTED, OPERAND_LISTED = "", "unbounded_reference", "dithered_encode", "operand_banks"
LAWS_LISTED, LEAK_LISTED = "readout_laws", "membrane_leak"


@dataclass(frozen=True)
class Assumption:
    """A clause a verdict rests on that the check does not read: an executor code property (``assumed_executor``) or
    a property of the reference (``assumed_reference``), the condition it is part of, its code site, and what tests it."""

    name: str
    status: str
    theorems: Tuple[str, ...]
    condition: str
    site: str
    statement: str
    tested_by: str = "the sampled run (512 inputs at atol 0 against the int64 golden or the identity program)"
    #: The condition whose established status discharges the assumption (it is then no longer assumed).
    discharged_by: str = ""
    listed_when: str = ALWAYS


ASSUMED: Tuple[Assumption, ...] = (
    Assumption("H0 dispatch", ASSUMED_EXECUTOR, (T1, P2), "H0",
               "models/spiking/hybrid/flow.py (SpikingHybridCoreFlow), chip_simulation/spiking_mode_policy.py",
               "the executor built from the declaration runs the declared semantics", discharged_by="source-names"),
    Assumption("H8 operand", ASSUMED_EXECUTOR, (T1, P2), "H8",
               "models/spiking/wire_semantics.py (lif_window_count), chip_simulation/ttfs/membrane_lattice.py",
               "every count or level a core reads lies on its lattice", discharged_by="kernels"),
    Assumption("R6 walk", ASSUMED_EXECUTOR, (T1, P2), "R6",
               "models/spiking/hybrid/executors/sync_counts.py, chip_simulation/ttfs/ttfs_segment.py, "
               "chip_simulation/value_run/value_execution.py (dependency_order)",
               "the count, TTFS and value walks visit a segment's cores in dependency order",
               discharged_by="source-names"),
    Assumption("stage-input local time", ASSUMED_EXECUTOR, (T1, P2), "R1",
               "models/spiking/hybrid/lif_step.py, models/spiking/hybrid/executors/packed_cycle.py",
               "every core reads a stage-input row in its own local time (cycle t at global cycle latency + t)",
               discharged_by="source-names"),
    Assumption("producer-local carry", ASSUMED_EXECUTOR, (T1,), "R2",
               "models/spiking/hybrid/executors/carry_record.py",
               "a carried raster is recorded in its producer's local time", discharged_by="source-names"),
    Assumption("per-core output windows", ASSUMED_EXECUTOR, (T1, P2), "R1",
               "models/spiking/hybrid/executors/single_spike.py",
               "every core's outputs are read over its own window [latency, latency + T)", discharged_by="source-names"),
    Assumption("H8-staircase kernel", ASSUMED_EXECUTOR, (P2,), "H8-staircase",
               "models/spiking/wire_semantics.py, chip_simulation/ttfs/ttfs_segment.py (closure fix MJ4)",
               "the staircase kernels take the integer charge", discharged_by="kernels"),
    Assumption("solved laws", ASSUMED_REFERENCE, (P2,), "solved-laws",
               "mapping/export/law_solver.py, mapping/lanes/law/solve.py", "every stamped law is the solver's from the "
               "network's calibrated ranges and the declared spec", "the model against the single-pass plan at zero "
               "tolerance on the sampled run", discharged_by="solved-laws", listed_when=LAWS_LISTED),
    Assumption("IR tiling", ASSUMED_REFERENCE, (T1, P2), "ir-tiling",
               "pipelining/pipeline_steps/mapping/soft_core_mapping_step.py:216-220 (the IR mapped at the declared "
               "per-core limits)", "the IR at the declared geometry computes what the IR at unbounded geometry "
               "computes (core geometry is cost-only); the reference is the identity program of the former",
               "the ir-tiling condition where the IR at unbounded geometry is given (E1 F1); else the X3a screen and "
               "K7 (sampled)", discharged_by="ir-tiling"),
    Assumption("identity builder", ASSUMED_REFERENCE, (T1, P2), "tiles",
               "mapping/packing/hybrid_build_pool.py (build_identity_hybrid_mapping)",
               "the identity builder shares code with the deployment builder, so a defect of the shared code is in "
               "both programs", "the sampled run against the int64 golden", discharged_by="identity-ir"),
    Assumption("neuron-keyed identity builder", ASSUMED_REFERENCE, (T1, P2), "ir-tiling",
               "mapping/packing/hybrid_build_pool.py (build_identity_hybrid_mapping), mapping/layout/segmentation.py "
               "(partition_ir_graph)", "the identity program is a function of the IR's neurons as ir-tiling keys them "
               "(each neuron's fan-in per source neuron, values, law, executed latency and stage, and channel; the "
               "host ops and program outputs), not of node ids, node order or tiling",
               "the sampled runs against the identity program at unbounded geometry (E1: the fuzz generator, X3a, "
               "the lattice probe)", discharged_by="identity-ir", listed_when=UNBOUNDED_LISTED),
    Assumption("dithered encode", ASSUMED_EXECUTOR, (T1, P2), "R4",
               "spiking/segment_boundary.py (_dither_channels), mapping/packing/phase_channels.py "
               "(stage_input_channels)", "a phase-dithered encode rotates every encoded channel by the program's "
               "channel table as channels_of reads it", "the sampled run; the X3a R4 arm switches it (the rotation "
               "keyed on stage-input positions)", discharged_by="source-names", listed_when=DITHERED_LISTED),
    Assumption("operand payload", ASSUMED_EXECUTOR, (T1, P2), "tiles",
               "chip_simulation/value_run/operand_payloads.py (materialize), chip_simulation/value_run/operand_blocks.py "
               "(bank_payload, fill_operand_blocks)", "every bound bank's cells are its payload write's codes per "
               "sample, at the binding's offset, shape and step", "the operand certificate (the payload edge at atol 0 "
               "on every written cell) and the sampled run", discharged_by="source-names", listed_when=OPERAND_LISTED),
    Assumption("operand payload width", ASSUMED_EXECUTOR, (T1, P2), "H8",
               "chip_simulation/value_run/operand_blocks.py (cells_beyond_width)", "every code a payload write holds lies "
               "within its bank's payload_bits grid, which the accumulator bound reads",
               "the operand certificate (cells beyond the width)", discharged_by="payload-width",
               listed_when=OPERAND_LISTED),
    Assumption("value-free control flow", ASSUMED_EXECUTOR, (T1, P2), "source-names",
               "the reference executors' stage loops, gathers, carries and stores", "no executor branches, indexes or "
               "shapes a tensor by a value, so the reads of one run are the reads of every input",
               discharged_by="value-flow"),
    Assumption("kernel separability", ASSUMED_EXECUTOR, (T1, P2), "H0",
               "models/spiking/lif_core_step.py, models/spiking/serial/fold.py, chip_simulation/ttfs/ttfs_segment.py, "
               "chip_simulation/value_run/value_law.py", "a kernel's output for a neuron and an image depends on that "
               "neuron's inputs, its stored values and that image alone", discharged_by="kernels"),
    Assumption("host batch independence", ASSUMED_EXECUTOR, (T1, P2), "host-per-sample",
               "mapping/support/host_kernel_evaluation.py", "a host op's output for an image does not depend on the "
               "images beside it", "the host-kernel replay of the sampled run (host_condition)",
               discharged_by="host-per-sample"),
    Assumption("membrane leak", ASSUMED_EXECUTOR, (T1,), "H0",
               "models/spiking/lif_core_step.py (lif_core_advance), models/spiking/membrane_leak.py",
               "the declared leak acts once per step of a neuron's own window, after the reset, on its whole charge, "
               "and every window starts from the declared reset state",
               "the sampled run; the X3a leak arms, which switch off each clause", discharged_by="kernels",
               listed_when=LEAK_LISTED),
)


@dataclass(frozen=True)
class Trusted:
    """What no condition of the check establishes and every verdict rests on."""

    name: str
    statement: str


#: The whole trusted base of a verdict that holds for every input, printed with it.
TRUSTED: Tuple[Trusted, ...] = (
    Trusted("integer semantics", "the integer rules the kernels are compared with (the int64 readout law, the threshold "
            "rule and its window count) are the semantics of the chip's cores"),
    Trusted("numerical library", "the tensor library's matrix product and elementwise arithmetic are exact on integers "
            "below the bound the check establishes, and act on each neuron and image apart"),
    Trusted("host library", "a host op's kernel gives one result for one input on one device"),
    Trusted("check code", "the check itself: its reading of the program, its run on source names and its recorder"),
)


