"""Decision classes: the partition of a program into passes, its shared copies and what stays resident."""

from __future__ import annotations

from typing import Mapping, Tuple

from mimarsinan.config_schema.registry.key_classes.vocabulary import AB, CO, ND

KEY_CLASSES: Mapping[str, Tuple[str, str]] = {
    "max_schedule_passes": (CO, "pass budget of the scheduled build; outputs unchanged by pass transparency"),
    "scheduling_latency_weight": (ND, "read by no run: it weights the wizard's scheduled hardware "
                                      "suggestion"),
    "allow_scheduling": (CO, "time-multiplexes core passes; outputs unchanged by pass transparency"),
    "residency_plan": (CO, "join of its fields: the executed pass partition and pinned set"),
    "position_multiplexing": (CO, "one copy of each shared bank serves its positions in turn: the pass "
                                  "partition, latency, carry and programmed cells only"),
    "pipelined_multiplexing": (CO, "layers share passes as a wavefront over resident copies: the pass "
                                   "partition, latency, carry and programmed cells only"),
    # [thru:k] the layer copies of pipelined multiplexing's wavefront groups (PL/thru/design.md (b)).
    "layer_replication": (CO, "more copies of a wavefront group's banks on its free cores: the pass partition, "
                              "latency, carry and programmed cells only"),
    "wavefront_group_cores": (CO, "the cores one copy of a wavefront group may take under layer replication: where "
                                  "groups end, so the pass partition, latency, carry and programmed cells only"),
    # [resident] the layer copies' allocation (a group alone, or every group resident), allotment per layer and
    # stationary layers.
    "layer_copies": (CO, "the copies of each layer's banks and whether every wavefront group, or some layers, stay "
                         "loaded together: the pass partition, latency, carry and programmed cells only"),
    "wavefront_group_ends": (CO, "the partition of the levels into wavefront groups stated as data: where groups "
                                 "end, so the pass partition, latency, carry and programmed cells only"),
    # [thru:w2] the batch pipeline of pipelined multiplexing (PL/thru/design.md (b)).
    "batch_pipeline_slots": (CO, "the inputs one run serves, sharing the wavefront groups' passes: the pass "
                                 "partition, latency, carry and programmed cells only"),
    "products_per_barrier": (CO, "the products of a core between two barriers: the order of the passes and which of "
                                 "them a barrier follows, so the pass partition, latency and carry only"),
    "unshared_layers_share_passes": (CO, "whether a layer of one instance joins the wavefront groups: where groups end, "
                                         "so the pass partition, latency, carry and programmed cells only"),
    "group_serves_batch": (CO, "whether a load of weights serves the whole batch or one run: the order of a batch's "
                               "runs, so the loads per inference only"),
    "write_bytes_beside_pass": (CO, "the weights written beside a pass into cores that compute nothing in its interval: "
                                    "when each core is written, so the exposed write time only"),
    "transfer_bytes_beside_pass": (CO, "the carried values moved beside a pass: when each value enters and leaves the "
                                       "buffer, so its room and the exposed transfer time only"),
    "carry_input_slots": (AB, "the inputs whose carried values the chip holds at once: a larger batch pipeline is "
                              "refused"),
    "reduction_core_banks": (CO, "a pool lane's window groups of one matrix share one bank copy: the pass "
                                 "partition, latency, carry and programmed cells only"),
    "multiplexed_layers": (CO, "which layers' banks share one copy under position multiplexing: the pass "
                               "partition, latency, carry and programmed cells only"),
    "split_wide_layers": (CO, "a kernel no pass holds runs in parts along its outputs, each on the whole fan-in and "
                              "the layer's one readout range: the tiling, the pass partition and programmed cells only"),
}
