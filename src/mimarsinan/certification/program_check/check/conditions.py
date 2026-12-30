"""[W15] The condition map, its named rules, which semantics need each condition, and the verdicts' finalization."""

from __future__ import annotations

from typing import Callable, Dict, Tuple
from mimarsinan.certification.program_check.declaration import (
    CASCADED_TTFS, STREAMED_LIF, SYNCHRONIZED_TTFS, WINDOWED_LIF, CheckDeclaration,
)
from mimarsinan.certification.program_check.report import (
    ESTABLISHED, FAILED, NOT_REQUIRED, UNDECIDED, VACUOUS, ConditionResult, ConditionSpec,
)


T1, P2 = "theorem1", "proposition2"


CONDITION_MAP: Tuple[ConditionSpec, ...] = (
    ConditionSpec("tiles", T1, "deployment", "the tiles reassemble to the identity program: every placed neuron's "
                  "executed fan-in summed per source, its bias and the stage and program I/O equal the identity's; "
                  "the placements are a bijection onto its neurons; every bank block is its core's grid; every neuron "
                  "on a bound bank reads the identity neuron's payload cells (bank, bank row and column, row source) "
                  "under the IR's binding table, and no operand block sits on a fused core; every memo and span "
                  "cache its derivation; host stages are its host ops, fixed functions"),
    ConditionSpec("H1-theta", T1, "program", "every core's stored singletons equal each resident's identity core's"),
    ConditionSpec("H1-latency", T1, "program", "the residents of a core share one identity (fused, ALAP) latency"),
    ConditionSpec("H5-collapse", T1, "program", "every carried wire delivers what the semantics owes a cut (the "
                  "raster under streamed LIF, a count re-encode otherwise), and no count is read shifted"),
    ConditionSpec("R1", T1, "program", "every in-unit edge keeps its fused latency difference as executed"),
    ConditionSpec("R2", T1, "program", "every carried slice is replayed at the fused delay L_c - 1 - L_p, and no "
                  "other slice is read late"),
    ConditionSpec("H5-skew", T1, "program", "R1 and R2"),
    ConditionSpec("H6", T1, "program", "a fused core's neurons carry their whole fan-in in one dot product, and a "
                  "fan-in split over physical cores has a converter that holds its whole sum"),
    ConditionSpec("H10", T1, "program", "a resident pass holds what its programming pass wrote; pinned cores fit "
                  "beside every pass on the declared pool, a wholly resident pass on its programming pass's cores, "
                  "every core of a declared type; only the first pass of a barrier interval writes, and an "
                  "interval is a run of passes; where a load serves the whole batch, a load is a run of passes and only "
                  "its first stage writes; a stated overlap schedule writes each tile whole on a core of its own, "
                  "after all writes of the core's earlier tiles and all products with them and before the interval of the "
                  "first product with the new one, beside no more bytes than an interval has room for"),
    ConditionSpec("R3", T1, "program", "a slice is carried exactly when the identity reads it inside its segment; no "
                  "identity segment boundary runs in-unit"),
    ConditionSpec("R4", T1, "program", "every slice a unit reads is of the kind the identity's unit reads it as, and "
                  "under a phase-dithered encode every encoded channel rotates by the channel identity of the IR "
                  "neuron at its program output (its channel at unbounded geometry, read off the IR)"),
    ConditionSpec("R5", T1, "program", "under windowed LIF every unit is one identity level unit, of its kind and "
                  "flag"),
    ConditionSpec("laws", T1, "program", "every core of an integer value program carries a law, its stamped columns "
                  "the IR node's solved law, each fused operand by the source its operand row reads"),
    ConditionSpec("H0", T1, "executor", "the program's form is the declared semantics' (level units only where "
                  "layers hand on whole counts, every multi-depth windowed stage levelled, every level flag its unit's)"),
    ConditionSpec("H7", T1, "executor", "on a per-event core: no co-residency, fan-in fragment, fused fan-in or level "
                  "unit, and every placed neuron folds its identity neuron's own events (source and weight) in its "
                  "slot order, so an output tile of a neuron split passes and a share of a fan-in does not (that the "
                  "executor folds these events alone, in this order, is source-names' and kernels')"),
    ConditionSpec("H8", T1, "executor", "integral weights and the biases an executor accumulates (a law core's is "
                  "its law's), every weight and code exact in each executor's upload dtype and every typed core's "
                  "codes on its type's grid, every threshold and starting membrane on the lattice of a "
                  "declared leak, and every charge below each executor's exact integer reach (a bound "
                  "bank's cells at its payload width)"),
    ConditionSpec("H9", T1, "executor", "every unit reads only produced nodes (its slices and its payload writes), "
                  "every node is produced once, no pass reads a node of its own barrier interval, no coalescing "
                  "group is cut, the refcount memos are fresh; under the "
                  "batch pipeline per input slot and node, a stage reads only its own slot's values and its slot lies "
                  "below the slots a run serves; where a load serves the whole batch, no stage reads a value of its own "
                  "group over the end of a load; under a stated overlap schedule a value that crosses loads leaves the "
                  "buffer after the interval that makes it and enters it before the first that reads it, and the buffer "
                  "holds what is in it"),
    ConditionSpec("R6", T1, "executor", "every unit's core graph is acyclic and every core read is walked"),
    ConditionSpec("H2", P2, "network", "window coverage", "a latency gap above one leaves coverage to the data"),
    ConditionSpec("H3", P2, "network", "no terminal overshoot", "a signed fan-in leaves overshoot to the data"),
    ConditionSpec("H4", P2, "network", "chase completion", "burst debt drains depending on the arrival pattern"),
    ConditionSpec("H8-staircase", P2, "network", "every staircase on the integer charge (integral lattice)"),
    ConditionSpec("N-identity", P2, "network", "compaction drops only dead rows and columns, and every row it drops "
                  "reads integer 0 under its reader's law (beside an offset grid: value 0 a whole-step code k, "
                  "M0 k = M_o, the ADC passing the dropped term unchanged)"),
    ConditionSpec("seam-currency", P2, "network", "every core reading a host op's output was trained at the gauge the op "
                  "emits, and every host op that owns its scale domain decodes each source at its producer's gauge "
                  "(calculus 11.2)",
                  "a core reading sources of different gauges folds them into its weights, which the program does not "
                  "tell apart (the install certificate decides it)"),
    ConditionSpec("solved-laws", P2, "network", "every IR core's law is the law the solver gives it from the network's "
                  "calibrated ranges and the declared spec"),
    ConditionSpec("half-step", P2, "network", "synchronized TTFS: no half-step folded (P3, P4 vacuous)",
                  "a folded half-step's single fold and bias-lattice representation are the conversion's, not the "
                  "program's (P3, P4)"),
    ConditionSpec("ir-tiling", T1, "reference", "the reference is an IR at unbounded geometry, and the IR at the "
                  "declared geometry holds each of its neurons once, read through the identity builder's compaction "
                  "(a neuron from which no path of reads leads to a network output, a host op or another observed value "
                  "in either IR may stand in one of them only, and the report names it), "
                  "with its fan-in (reassembled across tiles and coalescing groups), bias, threshold, scales, boundary "
                  "maps, grid, law and activation; under timed semantics both identity programs run it at one latency "
                  "in one stage; every host op the same function of the same neurons; the same program outputs; under "
                  "a dithered encode both identity programs key it on its channel (E1 F1; assumed where the IR at "
                  "unbounded geometry is not given)"),
    ConditionSpec("identity-ir", T1, "reference", "the single-pass plan holds each IR node on one core of its own, in the "
                  "stage and at the start step the IR gives it, with its fan-in, bias, threshold, boundary grid, law and "
                  "operand cells; its host ops, outputs and boundary maps are the IR's"),
    ConditionSpec("source-names", T1, "executor", "run once on source names, two images per input slot, the reference "
                  "executor delivers to every core row of the deployment and of the single-pass plan the source and the "
                  "step the program reads there (under integrate then emit each step of one train of its source, once; on "
                  "a per-event core each row's events in rank order, then the bias, then one end of the step), "
                  "hands every kernel the program's weights, bias, threshold, law and grids, and returns every output "
                  "from the neuron the program names"),
    ConditionSpec("value-flow", T1, "executor", "in a recorded run of both programs only copies touch a value outside the "
                  "declared kernels, no value indexes a copy, and none becomes a Python number or a shape but at sites "
                  "that refuse the run or print, and at the visits of an axon row that kernels runs one by one"),
    ConditionSpec("kernels", T1, "executor", "every kernel the executor runs equals the integer rule at each step of its "
                  "output for the program's own thresholds, laws, grids and window, and beside each step; the update of a "
                  "per-event core repeats one elementwise block per event for every number of events an axon can deliver, "
                  "and a visit without an own event changes nothing"),
    ConditionSpec("host-per-sample", T1, "program", "every host op of the deployment is evaluated one sample at a time"),
    ConditionSpec("payload-width", T1, "program", "every operand payload is written on its bank's own payload grid"),
)


#: Every named rule a condition's predicates raise (``test_condition_map`` holds each to a mutant or to ``UNMUTATED``).
RULES: Dict[str, Tuple[str, ...]] = {
    "tiles": ("fan_in", "coverage", "unplaced_column", "placement_extent", "foreign_node", "output_source",
              "output_width", "node_scales", "program_outputs", "host_op", "host_op_unread", "host_training",
              "identity_placement", "bank_content", "stale_memo", "fused_axons", "payload_cells", "operand_binding",
              "operand_on_fused_core"),
    "H1-theta": ("threshold", "activation_scale", "parameter_scale", "input_activation_scale", "boundary_grid"),
    "H1-latency": ("co_resident_latencies",),
    "H5-collapse": ("transfer", "wire_delivery", "shifted_count"),
    "R1": ("pin_count", "pinned_latency"),
    "R2": ("delivery_delay", "delay_on_encoded_slice"),
    "H6": ("partial_sums", "split_conversion"),
    "H10": ("resident_content", "no_programming_pass", "pinned_slot_overwritten", "pin_out_of_range",
            "undeclared_pool", "undeclared_core", "wavefront_layout", "wavefront_dark_core", "write_inside_interval",
            "barrier_order", "load_order", "write_inside_load", "overlap_without_loads", "write_place",
            "one_core_per_tile", "write_on_a_computing_core", "write_order", "read_during_write", "write_incomplete",
            "write_over_budget"),
    "R3": ("carry_scope", "mixed_segments", "boundary_edge_in_unit", "stale_memo"),
    "R4": ("phase_channel", "slice_kind", "multi_home_unit"),
    "R5": ("unit_kind", "mixed_levels", "level_flag"),
    "laws": ("stamped_law", "law_free_core", "operand_source"),
    "solved-laws": ("solved_law",),
    "H0": ("unlevelled_windowed_stage", "streamed_windowed_pass", "level_unit", "level_flag"),
    "H7": ("co_residency", "fan_in_fragment", "event_order", "fused_fan_in", "level_unit"),
    "H8": ("off_lattice", "input_range", "accumulation_bound", "law_magnitude", "upload_precision", "cell_width",
           "leak_lattice", "backend_bound"),
    "H9": ("reads_unproduced", "produced_twice", "output_unproduced", "coalescing_group_cut", "stale_memo",
           "payload_unproduced", "slot_scope", "slot_range", "read_inside_interval",
           "read_across_runs", "overlap_estimate", "unknown_transfer", "value_leaves_too_early",
           "value_not_in_buffer", "buffer_exceeded"),
    "R6": ("core_cycle", "unwalked_core"),
    "H8-staircase": ("off_lattice",),
    "N-identity": ("dropped_live_row", "dropped_output", "dropped_read_column", "dropped_offset_row"),
    "ir-tiling": ("reference_geometry", "unkeyed_neuron", "duplicate_neuron", "partial_sum_group", "missing_neuron",
                  "extra_neuron", "fan_in", "bias", "threshold", "neuron_scale", "boundary_grid", "law", "activation",
                  "executed_latency", "timing_derivation", "host_op", "host_op_unread", "program_outputs", "phase_channel"),
    "identity-ir": ("one_core", "fan_in", "bias", "threshold", "boundary_grid", "law", "payload_cells", "stage",
                    "start_step", "host_op", "host_op_unread", "program_outputs", "node_maps"),
    "source-names": ("input_rows", "executed_unit", "delivered_name", "unnamed_source", "window_train", "neuron_window",
                     "stage_entry", "encode_channel", "host_read", "output_name", "unexecuted_core", "payload_cells",
                     "kernel_weight", "kernel_bias", "kernel_charge", "kernel_threshold", "kernel_reset", "kernel_law",
                     "kernel_grid", "kernel_settings", "event_sequence", "executor_error"),
    "value-flow": ("undeclared_operation", "run_error"),
    "kernels": ("neuron_update", "update_lattice", "event_update", "absent_event", "event_visits", "visit_range",
                "unread_operation", "reencode", "value_law", "converter", "grid_read", "kernel_error"),
}


#: The named rules no seeded program fault breaks, with the reason.
UNMUTATED: Dict[Tuple[str, str], str] = {
    ("tiles", "identity_placement"): "the identity builder places every IR node once by construction; the rule "
                                     "guards a change of that builder",
    ("H1-theta", "boundary_grid"): "the same comparison (CORE_SINGLETON_PROPERTIES) as the three scale singletons "
                                   "whose mutants bite; a grid object is a value-domain singleton",
    ("R3", "boundary_edge_in_unit"): "a live in-unit edge across identity segments needs a unit spanning a host op; "
                                     "no builder makes one, and a record edit fires mixed_segments first",
    ("R5", "mixed_levels"): "a level unit holding two identity level units is a builder change (merging level "
                            "units), not a program edit",
}


#: Whether a semantics needs a condition (Lemmas 5, 6 and V; Proposition 2's cases), with the reason when not.
_SPIKING = lambda d: not d.value  # noqa: E731


REQUIRED: Dict[str, Tuple[Callable[[CheckDeclaration], bool], str]] = {
    "H1-latency": (lambda d: d.timed, "timing-free semantics: counts and values carry no spike timing"),
    "R1": (lambda d: d.timed, "timing-free semantics"), "R2": (lambda d: d.timed, "timing-free semantics"),
    "H5-skew": (lambda d: d.timed, "timing-free semantics"),
    "R3": (lambda d: d.timed, "a count or value carried across a cut equals its re-encode"),
    "R4": (_SPIKING, "the value domain has no spike encoder"),
    "R5": (lambda d: d.windowed, "only windowed LIF needs one unit per level"),
    "laws": (lambda d: d.value, "spiking cores carry no readout law"),
    "solved-laws": (lambda d: d.value, "spiking cores carry no readout law"),
    "H2": (lambda d: d.semantics == STREAMED_LIF, "holds inside a re-timed hop and under count or value executors"),
    "H3": (lambda d: d.semantics in (STREAMED_LIF, WINDOWED_LIF), "count and value executors are arrival-free"),
    "H4": (lambda d: d.semantics in (STREAMED_LIF, WINDOWED_LIF), "count and value executors are arrival-free"),
    "H8-staircase": (lambda d: not d.value and d.semantics != CASCADED_TTFS,
                     "no staircase (value domain) or Proposition 2 not claimed (cascaded TTFS)"),
    "seam-currency": (_SPIKING, "the value domain decodes no spike currency"),
    "half-step": (lambda d: d.semantics == SYNCHRONIZED_TTFS, "P3 and P4 are synchronized TTFS's preconditions"),
}


_VACUOUS_WHEN_EMPTY = ("H5-collapse", "R1", "R2", "H6", "laws", "R3", "R4", "R5", "seam-currency", "solved-laws", "host-per-sample",
                       "payload-width")


def _finalize(decl: CheckDeclaration, results: Dict[str, ConditionResult]) -> None:
    for name, result in results.items():
        result.settle()
        need, why = REQUIRED.get(name, (lambda d: True, ""))
        if not need(decl):
            extra = f"; {result.violation_count} violation(s) recorded" if result.violation_count else ""
            result.status, result.note = NOT_REQUIRED, why + extra
        elif result.violation_count:
            result.status = FAILED
        elif result.undecided_count:
            result.status = UNDECIDED
            result.note = result.note or result.undecided_text()
        elif result.status == ESTABLISHED and result.checked == 0 and name in _VACUOUS_WHEN_EMPTY:
            result.status, result.note = VACUOUS, result.note or "the program holds no element it constrains"
    skew = results["H5-skew"]
    if skew.status != NOT_REQUIRED:
        parts = [results["R1"].status, results["R2"].status]
        skew.status = FAILED if FAILED in parts else (VACUOUS if all(p == VACUOUS for p in parts) else ESTABLISHED)
