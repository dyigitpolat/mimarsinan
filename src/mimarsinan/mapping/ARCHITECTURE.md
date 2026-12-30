# mapping/ — PyTorch model → IR → packed hardware cores

Takes the mapper graph produced by `torch_mapping` (a `ModelRepresentation` of
`Mapper` nodes) and lowers it to deployable hardware: `IRMapping` materializes
weights into an `IRGraph` of `NeuralCore` / `ComputeOp` / `WeightBank` nodes,
pruning compacts and segments that graph, and packing bins the resulting soft
cores into `HardCore`s under `ChipCapabilities` constraints (flat or hybrid
multi-stage). Latency scheduling, shape-only layout estimation (for search),
layout verification, and chip export round out the path from trained model to
simulator-ready chip description. Design notes live beside the code in
`FIRING.md` (firing-mode contract) and `LATENCY.md` (which latency engine to
use when).

## Key files
| File | Purpose |
|---|---|
| `ir_mapping_class.py` | `IRMapping` — the unified full-weight mapper (emit mixin over the core base) |
| `ir_mapping_class_base.py` | `IRMappingCore` — mapping walk producing an `IRGraph`, built on the shape-only `LayoutIRMapping` tiling base |
| `ir_mapping_class_emit.py` | `IRMappingEmitMixin` — emits concrete `NeuralCore` nodes with materialized weights alongside the shape walk |
| `map_model_to_ir.py` | `map_model_to_ir` — one-call convenience wrapper around `IRMapping.map`; [U-DOOR] `mapper_phase_keys`; [U-TGAUGE3] the placement rule's walk side: `mapper_source_table` (every node's value element by element as the identity program's IR sources hold it, the producer and position of every IR node's outputs; kept per graph while its structure holds), `walk_layout_gauge` (a node's gauge per element through `support/gauge_placement.place_gauges`, each element at its producer's gauge read at its source index), `reshape_gauge` (in `support/gauge_placement.py`: a C-order reshape, `Mapper.keeps_element_order`, its element `k` is its source's element `k`) and `LayoutGaugePlacement`, the source walk's hook (`walk_out_scales(place=)`) that every source walk passes (`read_source_gauges`, `compute_per_source_scales`, `arm_compute_op_wrap_slots`): [U-TGAUGE4] each closed form holds only where its premise holds, read from the sources: a gauge of one value where every source holds that value, a join along the gauge axis, a residual lane join and a C-order reshape where every source's vector is one gauge per channel of that source (a perceptron's, the input's, a host op's aligned to its own channels, a closed form's over such sources: `support/gauge_placement.holds_channels`); any other layout over differing gauges is placed from the IR table, held per channel along its gauge axis where every channel's elements share one gauge (`support/gauge_placement.channel_form`), else per element (U-TGAUGE3 applied the closed forms on the propagated vector alone, so a stack held its first source's value and a join over an axis move kept a misaligned vector), so the stamped wrap slots and folds both twins compute with, and the walks' re-encodes and decodes, read each element at its producer's gauge; a producer's own gauge (`own_gauge_of`) is the one it emits each element at: a perceptron's threshold along its channel axis, a host op with its wrapper armed at its output scale as that wrapper broadcasts it (the deployed reader's `_emitted_gauge`) |
| `model_representation.py` | `ModelRepresentation` — mapper-graph DAG with a memory-frugal refcounted topological executor, perceptron enumeration, and the public graph accessors `execution_order()` / `consumer_map()` (used by the negative-boundary policy and channel-scale equalization); the execution order visits a mapper's sources and then its `run_after` ordering edges (`Mapper.run_after`, mappers it runs after without reading them: a write in place after every earlier reader of its storage, review round 16, targeted pass) |
| `channel_axis_walk.py` | Shared channel-axis walk SSOT: `channel_aligned_consumer_targets` follows `consumer_map()` edges through permute/leading-dim/mean-over-non-channel nodes (fan-out closure — one unalignable path voids the producer) to the perceptrons / host-Linear modules whose columns consume a producer's channel axis unmediated (`consumer_columns_unmediated`); behind M4 scale migration and the LIF affine fold's consumer discovery |
| `mapping_utils.py` | Legacy star re-export facade; import from the concrete modules in new code |
| `weight_programming.py` | [wsm] `WeightProgrammingReport`: the weight-programming boundary measured per packed program (events, params programmed vs unique, reuse factor) — printed + reporter-evented on every Hard Core Mapping run |
| `weight_reuse.py` | Time-domain weight-reuse phase classification of segments by `weight_bank_id` — a pure, total read of the IR (bankless graphs read all-reprogram) behind the ALWAYS-ON SoftCoreMappingStep reuse report; weight reuse is never configuration (the `allow_weight_reuse` knob is retired) |
| `crossbar_utilization.py` | [imc] `CrossbarUtilizationReport`: allocated crossbars and their occupancy (axon/neuron utilization, cell fill, unusable space, MAC + programming-bit energy proxies) — the IMC resource ledger, read from packed `HardCore` geometry; printed + reporter-evented + serialized (`write_utilization_record` -> `crossbar_utilization.json` in the run dir) on every Hard Core Mapping run `distinct_weight_cells` counts the cells that hold the network's weights once, from the deployed graph: a shared bank once whatever its copies, without a fused add's operand rows, pool cores or banks written per inference. A run that declares `weight_cell_census` seals it (`distinct_weight_cells` of the crossbar record), else the record keeps its bytes. |
| `softcore_elimination/` | [W6b] `SoftcoreEliminationReport`: the paper's HEADLINE metric — what fraction of the weight CELLS in MAPPED SOFTCORES structured elimination removed, measured per run instead of reconstructed by hand. TWO labelled views over the same run, answering different questions and both in the record: the AS-MAPPED (per-crossbar occupancy / MAC-site) view counts every mapped instance's own `a x n` cells with `surviving = (R-r)(C-c)`, so a bank instantiated on 65 crossbars counts 65 times; the PHYSICAL (weight storage) view counts shared structure ONCE and eliminates a bank row/column only when it is dead for EVERY sharing instance (the W3c intersection rule), which is strictly the more conservative number. [W6c] The mapped-layer ROW IS KEYED STRUCTURALLY, never on the name string (`identity.py`): two mapped softcores are the same layer iff they realize the same SOURCE PERCEPTRON, read off a provenance ladder — `NeuralCore.perceptron_index` (set by `MapperRepr.assign_perceptron_indices()` and threaded through every mapper), else the sharing `WeightBank.perceptron_index`, else weight identity `(weight_bank_id, weight_row_slice)`, else `node.id`. That is what makes the table survive a converter-built `nn.Sequential`, whose cores are named `_0_pos4_7_g0` / `_4_col0` / `_6_col0` and which the W6b lexical peeling degenerated into ONE BLANK ROW, and what stops the mapper's `_col{i}_tile_{s}_{e}` split/tile suffixes shattering one layer into one group per column. Names survive as DISPLAY LABELS only (`labels.py`): a row is labelled with the token-wise longest common prefix of its instances' names, whose leftover tail is trimmed against positional stems THIS graph exhibits (a stem varying inside a multi-instance row; a stem whose index equals the instance's own `perceptron_output_column` / window in the last name token; a stem shared as the final token of two or more distinct rows), with collisions reverting the trim — a label failure costs a pretty name, never a row. The repeat-collapse (`blocks_0_fc1` .. `blocks_6_fc1` -> `blocks_*_fc1`) is a PRESENTATION post-step over already-correct rows: it merges only rows whose label skeleton AND `(axons, neurons)` geometry agree and refuses when no named token survives the pattern, so `_0`/`_4`/`_6` never merge; the per-layer rows are kept beside the collapsed ones. PER-ARM columns (masked / closure / cascade, one shared denominator) come from the ledger's `EliminationArms`, so the same table doubles as the C1 evidence: closure-minus-masked is seed-group coupling, deployed-minus-closure is emergent propagation, PER SOFTCORE GROUP. Emitted at the SOFT-CORE mapping seam (`soft_core_mapping_ir_pruning.emit_softcore_elimination_record`) — the only point holding BOTH the mapping at full pre-elimination geometry AND the per-arm kill sets, since `prune_ir_graph` then compacts owned matrices and the weaker arms are gone; printed + reporter-evented + serialized (`softcore_elimination.json` and the drop-in paper table `softcore_elimination.md`) on every pruning run. `report_from_pruned_ir_graph` is the retrospective path over a stored IR (`scripts/softcore_elimination_from_ir.py`), with `geometry=as_stored` reproducing a hand computation that measured an already-compacted owned matrix against its post-compaction shape |
| `ir/` | Unified IR: `IRGraph` container, node types (`NeuralCore`, `ComputeOp`, `WeightBank`, `IRSource`), legacy conversions, and `deployment_dtype.py` — [U-DAR] the one record of the deployed arithmetic, per domain (`VALUE_ARITHMETIC`, `SPIKING_ARITHMETIC`: the device and its rule `deployed_host_device`, the core dtype, the host-kernel rule (the value domain's float64 twin; a spiking domain's stored module, a kernel without a floating tensor at float32), the host-gather, input, boundary-buffer and final-read dtypes, the integer form and the tie-rule plane per evaluation; `computeop_deployment_dtype` is the spiking host-kernel rule), read by every evaluation of a deployed program (`chip_simulation`'s host evaluator and executors, the censuses, the certificates, the static check's declaration, the randomized executors) and by the constant fold and its probe; it imports nothing of `chip_simulation` (a plan's domain is selected in `chip_simulation/deployed_host.deployed_arithmetic`). `ComputeOp` exposes TWO execution seams over the same body because it BORROWS its host module from the live model: `execute_on_gathered` is the DEPLOYMENT seam and owns placement (it moves the module onto the buffer device and leaves it there); `probe_on_gathered` is the ANALYSIS seam used by liveness transfer, the constant lattice and the zero-preservation certificate, and restores the borrowed placement exactly — probing with a fabricated CPU tensor otherwise half-migrates the model [N2] `dynamic_bank.py`: `DynamicBankBinding` (a bank whose matrix is the payload a host op writes per inference: source op, payload shape and offset, batch index, payload bits and step), `IRGraph.dynamic_bank_bindings` (empty by default; a legacy unpickle reads an empty table), `validate_bindings` (one binding per bank, the bank's shape, the write before every instance, value domain only, no pruned operand bank; each refused by name, `OperandBindingError`), and `carry_bindings` puts the table on a program built from the graph (both hybrid builders call it); [E6] `stage_bound_banks` and `stage_payload_sources` are the one rule for the bound banks a neural stage holds and the payload writes it reads, read by the value flow, the shared refcounts (`packing/executed_reads.consumer_counts`) and the static check. |
| `mappers/` | Mapper hierarchy consumed by the graph: base, structural, perceptron, leading-dim, conv1d/conv2d, scale propagation (`base.py`: `Mapper.map_to_ir` maps every unmapped mapper it reads first, from an explicit stack, in the post-order the recursive walk visited, each mapper after its own sources in the order it reads them, so the IR's nodes, ids and sources are the recursive walk's and a deep graph nests no Python frames, Wave 1 coverage W3; a source that is not a `Mapper` with this walk is read through its own `map_to_ir` by its reader; `structural.py`: `ConcatMapper` concatenates its operands' IR source arrays along `dim` counted from the end of the traced `rank`, a vector's array being (1, F) or (F,) and the operands given one rank with leading unit axes, which is IR axis 0 for the leading per-sample axis, channels or tokens, as before; a pickle without `rank` concatenates along IR axis 0 for every `dim`; `perceptron_mapper.py`: `PerceptronMapper` lowers a Linear on the last axis of a per-sample input of rank 3 or more (a channels-last `(H, W, C)` input, `leading_axes`) as the rank-2 case with its leading axes flattened, the sources reshaped to `(positions, fan-in)` and the outputs back, both the FC mapping and the encoding compute-op path, Wave 1 coverage W4; it refuses by name, `PerceptronFanInError`, a Linear whose per-sample input neither flattens to its fan-in nor has it as an axis of a rank-2 input or the last axis of a higher-rank one, naming its FX node and the shapes, review round 13; its softcore flowchart estimate counts the output's leading positions as instances) [N2] `operand/`: `OperandContractionMapper` (a Contraction of the operand form lowered onto dynamic operand banks: one `OperandPerceptron` per index of the batch axes with its readout, its entry grid where the streamed operand is host-fed and its payload grid where the payload is not on its producer's grid; operands read their producers through flat index maps proven by two distinct-value probes, `gather_chain.py`; a positive constant scale and a ReLU that are the product's only reader fold into the bank's law, `followers.py`; the float path before stamping, the exact integer path after; the IR emission `emission.py`: one `OperandWrite` host op run right after the last node it reads on every walk (`LayoutIRMapping.run_after`), one bound bank per batch index, one core instance per streamed vector, with the operand core role and, [E6] as a conv's bank positions, its instance index as `perceptron_output_column`, so every operand neuron has its own identity) and `consumer_groups.py` (a producer's channels partitioned by the readers that read them whole, payload groups flagged). [U-SC2] The scale walk carries one gauge per output channel (`support/gauge_channels.py`: `gauge_axis`, `gauge_channels`, `align_gauge`): a host op re-spreads its gauge over its own channels, a channel-changing armed op emits one gauge, a concatenation along the channel axis joins the aligned parts, and `ScaleNormalizingWrapper` decodes a per-channel slot along a channel-first input's axis 1 (`channel_axis`, from the policy's `wrap_channel_axis`); `mappers/source_gauges.py` is the walk's pure twin (`read_source_gauges`), which a wire-currency twin reads without stamping. [U-PFOLD] `position_cores.py`: a perceptron whose fold is held per position maps each position to a core of its own row (`perceptron_mapper` over a linear's positions, `conv_helpers` over a convolution's output positions), positions of one fold and one bias sharing one weight bank and its shared cores, every other row its own bank; a bank serves one fold by construction, so the fold's refusal is an assertion there (`assert_one_fold_per_core`). |
| `layout/` | Shape-only layout SSoT (`LayoutIRMapping`, layout plan/packer, segmentation) for fast architecture-search estimation. A `LayoutSoftCoreSpec` carries the two identities the mapper knows at emission — `bank_id` (which shared matrix it reads) and `perceptron_index` (which source layer emitted it) — so bank-clustered scheduling and every layer rollup key on facts instead of on core-name string conventions. A recorded `LayoutSoftCoreSpec` predates elimination, so `softcore_spec_adapter.spec_at_compacted_extent` re-sizes it onto what the instance will actually occupy before any scheduling decision reads it (identity when nothing was eliminated). [TS4] `LayoutPackingResult.verdict` (additive, default `feasible`) says WHY a pack ended that way — `feasible` / `proven_infeasible` / `heuristic_failed` — with `pack_layout` consulting `packing/infeasibility_proofs.py` only on the failure path and tagging the refusal message with the class; `feasible: bool` keeps its exact meaning, so every downstream reader is unchanged. [H0, CL1 fix round] `segmentation.segment_depth_groups` levels a coalescing group as one unit (its whole-fan-in cores at the group's depth), so a windowed segment holding one is re-timed per hop as its identity program is; only a psum group keeps its segment whole. [U-AX] Under per-axon weight sign a walk that holds the network's weights (the scaling ladder's, the joint search's) is given a `SignRowCensus` (`ir_mapping/sign_rows.py`, `sign_row_census` from the declared `weight_bits`): it records each core's matrix as `IRMapping` builds it and states each softcore's rows as the build packs them, `sign_split.physical_row_counts` (1 + mixed per row, the rule `compaction.deployed_row_counts` reads) on the quantizer's grid for weights with no trained scale, so the candidate and the executed planes count the same rows; a walk without the census, or holding a core whose weights it cannot read, keeps two rows per input, an upper bound named by `physical_rows` (`layout_types.PhysicalRows`), which the ladder's census and row carry and `design_point.rows.plane_agreement` names as the cause of any disagreement |
| `platform/` | `ChipCapabilities` (whose `capability_bits()` serves the COMPLETE declaration, derived from the dataclass so a new capability cannot go silently unforwarded -- and POPULATED from the declaration, `from_platform_constraints` resolving the core geometry through `resolve_platform_mapping_params` so `max_axons`/`max_neurons`/`hardware_bias` are the platform's answer rather than unread defaults on what is a trust channel, and whose `layout_kwargs()` is the subset every layout/verify entry point takes — the permission bits PLUS `max_schedule_passes`, without which a preview or a search candidate describes a pass structure the chip never runs), `MappingStrategy`, platform constraints, `core_residency.py` (THE module for the concept, absorbing the former `threshold_grouping.py`: the SSOT for the per-core values a hardware core stores exactly ONE of — threshold, activation/parameter/input-activation scales, boundary grid — each with its own comparator, since these are floats, tensors and opaque objects; `adopt_or_check` makes the first softcore into a hard core set them and every later one AGREE, raising rather than silently computing against another core's value; a property the target does NOT constrain is instead recorded PER NEURON RANGE (mirroring how `hardware_bias` is merged), because relaxing a constraint means the hardware stores one value per neuron, never that the check is skipped -- and the scalar stays unset so it cannot masquerade as representing them all, and `residency_key` derives the co-residency equivalence class from the same declaration so a key can never authorize a merge the hardware cannot represent. ONE PRODUCER: the layout finalizer assigns every softcore its `residency_class_id` and everyone else READS it — `legacy_convert.neural_core_to_soft_core` takes the id from the core's `layout_softcore_index` rather than deriving its own, because a SoftCore that computed its own would disagree with the layout specs the capacity splitter packs against and the splitter would size sub-segments the runtime packer cannot honour. Where there is no layout record to read, BOTH sides fall back to the source-perceptron proxy together and the spec's `residency_basis` records that as `provenance_fallback`, since ids from different bases are not comparable; `latency` is excluded because schedule_split aggregates it as a max, `hardware_bias` because add_softcore merges it per neuron range), GRANULARITY is declared PER QUANTITY (`Granularity.ABSENT / PER_CORE / PER_NEURON`) rather than by a threshold-specific flag, because `threshold` and `parameter_scale` are alternative ENCODINGS of one quantity, not independent fields: `export/chip_quantize` folds the weight scale into the firing threshold and resets `parameter_scale` to 1.0 since a spiking chip carries no scale register (nevresim has none at all), while a value-domain target is the mirror image -- no firing threshold, a real quantization scale -- so only PER_CORE quantities constrain residency, PER_NEURON ones are stored per range, and ABSENT ones are vacuous; tiling/coalescing structure, the `PackagingContract` SSOT (what op shapes a target's cores accept: spiking perceptron vs value-domain affine packaging), and `imc_platforms.py`'s named `IMCPlatform` registry — 14 literature-sourced chips (data split into `imc_platforms_literature.py` to keep both files under the LOC budget) transcribed verbatim from the extraction cards of `13_chip_geometries.json` (12 from the structured-elimination workspace at research-tree tag `checkpoint/structured-elimination-2026-07-29`, `hermes_64` and `puma_node_like` from the TCAD CL2 cards; provenance quote + location per platform), each carrying a `claim_eligibility` class (headline-eligible / curve-only / occupancy-only / quarantined / synthetic), plus a provenance ratchet: `get_imc_platform` refuses `PLACEHOLDER_PROVENANCE` at retrieval so an unsourced geometry can never reach a run through the named registry. [CL-SG] `platform_constraints.py` owns the weight-sign vocabulary (`PER_SYNAPSE`, `PER_AXON`, `pool_sign_granularity`, `rows_per_input`): the fan-in tiler budgets `floor(max_axons / r)` logical inputs less the bias row (r = 2 under per_axon: 127 on ODIN's 256 rows), `PlatformMappingParams.rows_per_input` carries r to the layout walks (a walk that reads no weights records r rows per input, the worst case; [U-AX] one that holds the network's weights states the deployed rows, see `layout/`) and `row_capacity` to the capacity bound [closure fix round] `carries_sign_register(axons, neurons, cores)`: whether a shape-only packed core holds a per-row sign register (a core of a declared per-axon type, or a fused core with a per-axon component; where two declared types of opposite granularity share a geometry it counts the register, and the record signs per core); [U-C4] `weight_cells.py` owns the cells per stored weight (`cells_per_weight`, `weight_cell_rows`: a block of rows x columns per weight): a core type's `max_axons` x `max_neurons` stay the weights the mapping packs, its array is that times the block (`array_extent`), a target bundle's geometry counts cells and its cores hold it over the block (`weight_capacity`, refused by name where the cells hold no whole weights: NeuRRAM's differential pairs, 2 cells on 2 rows; ISAAC-like's bit slices, 8 cells on 1 row; [targeted M1] PRIME's crossbar pairs of positive and negative weights, 2 cells on 1 row), and both doors refuse a count above 1 without its rows; [U-CR C-3] a core type priced under a technology (the one it names, `write_physics`, `compute_physics`, else the run's `platform_physics_profile`, the target's) whose chip description states a block states its own block (the description's, or another such as a bit-sliced pair) or is refused by name at the run door, where the conversion model's count is held (`technology_block_errors` over `target_bundles.technology_blocks`); so cores that replace a target's (`target_overrides.cores`) without the block refuse there; [U-CHIPKEYS] `descriptions/` holds the one loader rule for the keys that change the computation (`computation_keys`: every chip description states each, the paper's chip-description list by core semantics plus every function-bearing key it sets, from its source with the quote, its location and the span that reads the value, or names it unstated with a note, assumed by name where it still sets one; `target_bundles.load_bundle` refuses a missing statement by name, `ChipKeyUnstatedError`; the function-bearing keys of the chip groups are swept, each a chip key or a deployment choice with why), the produced realizations a description declares (`realizations`: a declared geometry, the keys the produced design changes, their statements and the record that produced it, addressed as `<bundle>@<realization>` through `get_target_bundle` and `target_names`), and the departure readers moved from `target_bundles` (`departures`, re-exported there); [U-CHIPKEYS2] the reading rule every statement is judged by (`readings`: one integer token per integer field in its span or the one number its unit anchors, one span per field of an object, a closed value never spelled as another option, and the weight grid's composition beside it, the cells per weight and the cell precision with the named law that composes them); a realization states its pricing, its own profile or pricing absent, never its bundle's by inheritance; a faithfulness may state the configuration its class rests on (`given`, in the label); [U-CHIPKEYS3] a span starts and ends at its quote's token boundaries, assumed fields are judged, the weight grid's slices (`slices_per_weight`) are named apart from the core field `cells_per_weight` (each core count whole copies of them), a third statement form states a computation the key cannot hold (`departs`: the source's computation with its quote, the value assumed in its place and why; the label prints the departure), and a stated pricing absence (a bundle's or a realization's) is read at the run door (`departures.declared_pricing_refusal` at the expansion and at the scaling ladder's platform builder, `absolute_pricing_refusal` at the pricer's entries); [U-CHIPKEYS4] a description's faithfulness names no pricing: where it states none (neither a profile nor its absence), its label names the pricing the run resolves (`departures.run_faithfulness` over the resolver's own reading, `resolve.priced_under`), one source for the run door's label, the absolute-pricing refusal and the scripts' labels; a derivation entry's fields are closed; and a realization's record is judged by form at load, its report's content carried, not judged. `cell_error/`: the published write error of a chip's cells as data (`descriptions/neurram.json`, `hermes_64.json`: the std against the target conductance or weight at each published age, the encoding, the programming iterations, how an input is driven, the reading error of the digitized curves and every source) and `CellErrorLaw`, the std of a weight code in a layer. A core type declares it by `cell_error`; the array executor draws it, and a deployment run refuses it by name (`refuse_pipeline_run`), because its executors hold ideal arrays |
| `pruning/` | IR pruning, liveness semantics, mask/compaction application, boundary policy, graph segmentation. [W3] The propagation-mode axis (`graph/propagation_mode.py`, config key `elimination_propagation`: masked = allocation-naive lower bound, closure = one-hop DepGraph-equivalent coupling, cascade = full fixpoint DEFAULT) threads pipeline config -> `prune_ir_graph` -> `compute_global_pruned_sets` -> the kernel; `elimination_ledger/` attributes every kill (SEED / CLOSURE-COUPLING / EMERGENT-PROPAGATION / liveness-DEAD) with per-kill propagation depth + fixpoint iteration count, reconciled against the production kill sets, emitted on every pruning run; [W6b] its `arm_runs.py` (`EliminationArms` / `compute_elimination_arms`) is the SSOT for the masked / closure / requested arm runs over one seeded graph, shared by the ledger and by `mapping/softcore_elimination/` so a deployment pays for the arms once; [W6c] `EliminationArms` also CARRIES the analysis inputs it ran with, and `compute_elimination_ledger` consumes those (including for the liveness pass) instead of its own defaults, refusing loudly any `zero_threshold` / `spiking_mode` / transfer / folding value that contradicts them and any second seed set. `certificate/` [W1] is the cascade equivalence certificate (bit-exact value parity of pruned+compacted vs seeded-uncompacted on dyadic-grid instances, zero-preserving host-op registry, shared-bank union rule; `elimination_propagation` selects the certified arm) — library + tests only, nothing on the default pipeline path calls it. [W4b-2] Both of its refusal gates take the constant lattice as an INPUT: an op whose whole output is a folded constant needs no zero-preservation knowledge, and it is grid-preserving whenever those constants are on the grid — which is exactly how a `sigmoid(0)=0.5` fold certifies while a `GELU(c!=0)` fold — execution-exact but grid-breaking — makes the certificate refuse the instance, the established refuse-to-certify honesty rather than a silent pass. [W3c] Shared-bank aggregation (`graph/pruning_graph_refresh.py::_refresh_bank_pruning`, also the alias fixpoint reused by masked/closure and the depth replay) kills a physical bank row/column only when it is dead in EVERY sharing instance's view (per-column intersection over the nodes whose `weight_row_slice` covers it); propagation-discovered deadness in one instance (starved/orphaned column of a weight-shared per-token linear) stays per-node and never drops another sharer's live signal — explicit bank-level seeds remain shared by construction. Pinned by the asymmetric-orphan certificate vehicle in `tests/unit/mapping/test_shared_bank_asymmetric_orphan.py`. [W4b] `liveness_transfer/` is the per-op LivenessTransfer registry (config key `computeop_liveness_transfers`: full DEFAULT / identity_only kill-switch = the pre-W4b relay): ComputeOps relay deadness through ELEMENTWISE_1TO1 (checked zero-preserving activations, reusing `certificate/zero_preserving.py`), INDEX_BIJECTION (flatten/reshape/permute — double distinct-value probe of the op's own execution seam), and REGION_REDUCE (avg/max pool receptive fields from module params + recorded shapes); everything else — LayerNorm/softmax/attention/multi-input joins/unknown ops — is a conservative OPAQUE barrier whose referenced producers stay starvation-guarded. `build_computeop_transfer_index` composes transfers through op chains into forward producer sets (op output dead iff ALL mapped producers dead), through-op effective consumers (backward orphaning), and protected ports; closure (one hop — transfer ops are transparent wiring, matching torch-pruning coupling through activations), the cascade fixpoint, and the ledger's depth replay all consume the SAME index, so replay reconciliation still guards divergence by construction. [W4b-2] The same package carries CONSTANT-LATTICE PROPAGATION (config key `elimination_constant_folding`: full DEFAULT / off kill-switch, forced off by `identity_only` transfers), which generalizes "dead" to "carries a known value every timestep": the lattice is `TOP > CONST(c)` over structural lines with one-way descent (`constant_lattice.py` — an OFF axon reads 0.0, an ALWAYS-ON axon reads 1.0, an ELIMINATED producer column reads 0.0, so W4b-1 elimination IS the CONST(0) case rather than a separate mechanism, and a non-monotone re-derivation RAISES). ONE generic ComputeOp rule (`constant_transfer.py`): output `o` is CONST iff every input in `region(o)` is CONST — `region` being the W4b-1 `LivenessTransfer` relation, or the whole input vector for OPAQUE ops — with the value obtained by EXECUTING the op's own seam AT THE DEPLOYMENT DTYPE (`ir/deployment_dtype.py`) under three bit-exact agreement probes (determinism, batch-size independence — this is what refuses a `Linear`, whose GEMM reassociates differently from the batch-1 GEMV — and eval/as-deployed mode independence), a deployment-dtype CARRIABILITY gate (a constant the deployment cannot represent exactly never sat on that line, so probing the rounded value is refused), and two distinct fillers on the TOP inputs, so an under-reporting relation degrades to TOP instead of to a wrong constant; zero-preservation is NOT required, so `sigmoid(0)=0.5`, `LayerNorm(0)=bias`, attention and residual joins all fold. There is no cross-precision comparison: the constant IS the deployed value by construction. Each fold is then CLASSIFIED with the `is_on_grid` SSOT as grid-certifiable or execution-exact-only (`GELU(c!=0)`), and the split is surfaced as counts on the ledger's `constant_fold` attribution — the refusal is legible, and constants are never snapped onto the grid. Probe batteries are memoised RUN-SCOPED (`liveness_transfer/probe_memo.py`, bitwise input keys, refusals cached): `compute_elimination_arms` threads one memo through masked/closure/cascade and exposes it (`EliminationArms.probe_memo`) for the ledger's replay context, so one run pays each battery once — bit-identical by purity (modules un-mutated by folds, RNG forked). The exact NeuralCore fold (`constant_core.py`): a CONST(c) axon row's contribution `c*W[r,:]` moves onto the core's EXISTING constant carrier — an always-on axon row (the crossbar bias encoding `chip_export` already folds into `hardware_bias`) or an owned `hardware_bias` vector, never an invented one — and row `r` is then eliminated exactly; a column all of whose contributing rows are eliminated/folded emits `(W[carrier,j]+b_j)/theta`, which is why BIAS_ONLY collapse (the 1x1 core deleted, its constant folded onward) falls out of the lattice instead of being a special case. Bank-backed cores READ their carrier (they can still be CONST producers) but never WRITE it: bank rows are shared physical structure removed by the W3c intersection rule, so a per-instance bias fold would double-count. Non-zero folds are additionally gated on the chip domain (`constant_policy.py`): exact only in the value/MVM domain, because a rate-coded spike train matches a per-timestep bias only in its window integral — CONST(0) folding stays exact in every domain. Arm semantics: masked never folds, closure sweeps once with `cross_core=False` (a CONST line kills its readers, but discovering a constant COLUMN is emergent deadness), cascade sweeps to fixpoint; the ledger gains a `constant_fold` attribution category carved out before the arm-difference buckets, and `graph/constant_reanalysis.py` is the PURE retrospective entry point that re-harvests a stored IR + seeds at zero GPU cost |
| `noc/` | [N2] Shape-only NoC fragments of a candidate: `wire_census.py` — the distinct-wire census recorded during the layout walk (`pair_wires[(p, c)]` = distinct neurons of softcore p feeding softcore c, the message-generation basis; per-consumer network-input/host-boundary cells and always-on cells incl. the bias axon), one `record_emission_census` call per softcore emission and `build_wire_census` folding host-producer cells into input wires; `fragments.py` — `collect_noc_fragments` mirrors `compute_mapping_stats`'s pass planning (same `plan_segment_passes`, same `pack_layout`) but packs EVERY pass with `collect_placements=True`, sealing per-pass `(global softcore index, hardcore index)` placements; cross-pass pairs are carry traffic, excluded by pass membership. [fix_b] The census carries the walk's runs (`spec_runs`: each spec's builder segment, the host ops before its node in program order), so a plane holding it plans U1 on the builder's segments (`partition_ir_graph`, whose capacity split cuts a run at its specs' depth segments) and the fragments state the segments planned (`LayoutNocFragments.runs`, the closure's one field; None under a declared plan's composition, which plans on depth segments), which the stage latencies, stage placements (`stages.py`, `spec_segments`), carry spans and pass rows read; a projection shortcut is then its own pass, as built (CIFAR ResNet-18 w1/4: 26 passes, where the depth segments gave 23). Each pass also seals a `PassProgram` — its occupied cores' used-row x used-column cells and whether the residency law leaves its weights installed — which is what lets a candidate price core init, per-core programming and the DMA payload without a deployment. The candidate NoC estimator consumes exactly this plus the resolved floorplan and declared activity [closure fix round, CL-SG] `PassProgram.core_sign_rows` carries, per packed core, the used rows its per-row sign register signs (`collect_noc_fragments(declared_cores=...)`, by `platform_constraints.carries_sign_register`), which the one payload rule (`deployment_record/build/payload_sizes.core_payload_bytes`) reads on the candidate plane |
| `packing/` | `SoftCore`/`HardCore` bin packing, placement engine, `placement_cost.py` (THE placement objective: `bank_affinity_cost` is 0 when a hard core already hosts the softcore's bank and the introduced weight area otherwise, and `placement_cost` orders it BEFORE geometric fit. It models the PRECONDITION for cross-pass weight residency — clustering one bank's instances onto the same physical core is what lets `try_bank_clustered_passes` keep that bank resident, which is where `weight_programming` credits reuse via `schedule_weights_resident`. It is explicitly NOT an intra-pass discount: block-diagonal placement writes each instance into its own sub-region, so every placement is charged its area even when two instances share a bank and a core. Bank affinity is thus a stated preference rather than an accident of `threshold_group_id == weight_bank_id`, and further terms extend the tuple without the packer learning about them), hybrid multi-stage mapping (`HybridHardCoreMapping`). [C3 fused] `packing/retimed_levels.py`: windowed-lif re-timing keeps segments FUSED (one honest neural stage) and attaches per-depth-level EXECUTION stages built by the same flush path the historical per-hop split used; the shared stage loop runs them through each backend's ordinary per-stage path, so every hop boundary is still the identical decode/re-encode chain while the program artifact stays single-segment. [U4] `softcore/compaction.py` is the POST-COMPACTION GEOMETRY SSOT: one `compaction_keep_indices` rule behind both the runtime compactor (`compact_soft_core_mapping`) and the predicates every capacity/scheduling decision sizes with — `compacted_core_extent` (what an instance will occupy) and `eliminated_core_extent` (what a pre-elimination record must be corrected by). Pass composition runs BEFORE that compaction is materialized, so a weight-shared instance carries its elimination as masks at composition time; sizing it from the bank's own matrix made the pass ladder blind to sparsity. [Defect B] A hard core STORES `softcore/matrix_placement.py` PLACEMENT DESCRIPTORS (shared payload reference + optional keep-row/keep-col index arrays + block offsets + extents), never a per-core dense grid: `compact_soft_core_mapping` records elimination as keep-indices against the SHARED bank payload instead of an `np.ix_` float64 copy per instance, and `add_softcore` records a placement instead of pasting into a padded grid. `get_core_matrix()` resolves the full `axons_per_core x neurons_per_core` grid on demand — byte-identical to the retired eager path, returning the SHARED payload object unchanged for an exact-fit single plain placement (the pickle-memoization / upload-dedup mechanism) and materializing a TRANSIENT composite otherwise, so consumers MUST hoist one resolution per core above any per-neuron or per-element loop; `core_matrix_key()` + `core_matrix_payloads()` are the content identity a dedup memo keys on. Writing `core.core_matrix = arr` switches a core to OWNED-DENSE and takes precedence (synthetic/profiling factories, corrupted-program tests). Public bank metadata still nulls on compaction, because the bank fast paths in ttfs/stage_io read `bank[axon_range, neuron_range]` directly and a compacted instance is no longer that region. [TS4] `packing/infeasibility_proofs.py` is the ONE home for what a refusal PROVES: two pure, sound provers — `no_core_type_fits` (a placed unit lands on ONE declared type, so a demand no type covers in a dimension nothing relaxes has no placement; splitting relaxes NEURONS, a spreading mechanism relaxes AXONS, and the caller declares which, because the placement engine fuses hardcores whatever `allow_coalescing` said) and `cells_exceed_total_capacity` (splitting and coalescing PARTITION a softcore's cells and fusion only sums same-type crossbars, so no permission shrinks the demand or grows the declaration; scoped to ONE pack, since scheduling reuses cores across passes) — plus the verdict vocabulary and the `[class] message` tag every refusal carries. Incompleteness is by design: whatever no prover fires on stays `heuristic_failed`, never a claim. [CL-SG] `softcore/sign_split.py` is per-axon weight sign (a core type's `weight_sign_granularity: per_axon`, one static sign per axon row, ODIN's `SPI_SYN_SIGN`): after compaction and before packing (packing is block-diagonal, so per soft core) every mixed-sign row splits into an adjacent W+ then W- pair over a duplicated source (a distinct `SpikeSource`, since `_finalize_sources` remaps in place), single-sign and all-zero rows keep one row. The descriptor stays the shared payload: `compact_keep_rows` repeats a mixed row, the declared-only `compact_row_signs` signs every row, the hard core holds a `SignedRowPlacement` whose content key carries the signs, bank bookkeeping drops as compaction drops it; neuron-split fragments re-derive their split from the logical columns (`logical_view`). Exact on the integer grid (W+ + W- = W per entry), so a weight off the grid is refused by name (`SignSplitError`); a per-synapse pool is a no-op that sets no attribute. `compaction.deployed_core_extent` / `deployed_row_counts` are the deployed-geometry SSOT (compaction then the split) the scheduled specs (`spec_at_deployed_extent`), the coalescing budget and the capacity bound read, so the planner and the packer coincide; a pool that mixes granularities folds to per_axon [closure fix round, X3] a fused hard core is per-axon when any component is (the fold `pool_sign_granularity` applies, `softcore/hard_core_mapping.py`), so the per-axon row gate checks it whatever order the pool declares its types in. [W33] `pass_timing.late_stage_input_readers(stage, nodes=None)` names the hard cores of a stage that read a stage-input row (of the given nodes, or any) above their executed latency 0: the facts the stage-input timing guard (`models/spiking/hybrid/carry.require_backend_replay`) reads. [E1] `phase_channels` keys every stage-input channel on its IR neuron's channel at unbounded geometry (a perceptron node's `perceptron_output_slice` start plus its pre-compaction column, then the packer's reindexing; a host op's and the raw input's output index; a bank-backed node's pre-pruning survivors are held to its column count as an owned matrix's are): both builders attach the table to the program (`HybridHardCoreMapping.node_phase_channels`), the phase-dithered encode rotates each channel by it (`stage_input_channels`, `spiking/segment_boundary.py`) and refuses by name a channel with none (`PhaseChannelRefusal`), so no cost-only decision moves a dithered train; it replaces CL1's fused positions (`pass_positions`, removed). [W15] `executed_reads` holds the one definition of what an executor reads of a built program, shared by the executors and the static check: `slice_deliveries` (per input slice of an executed unit, its kind, a replayed raster, a count re-encode, a cached host train or an encode, and the delay the stage loop applies; `replay_carried_slices` runs on it), `bank_read` and `executed_weights` (the bank fast path the HCM and TTFS uploads take, else the grid; a bank block whose shape is not the core's used extent reads the grid too, so the static check names it, `bank_content`, instead of stopping on a broadcast error: the exact unit's verify minor V4, CL9 of integration pass 2), and `MEMOS` with `stale_memos` (every memo and span cache an executor reads, with the derivation its accessor computes: `consumer_counts`, which [E6] counts each neural stage's payload writes as the value flow does, `op_source_counts_fresh`, the carried outputs, the span caches) [N2] `canonical.py`: core roles (`declared_core_roles`: on a chip that declares an operand core type beside static ones, operand types take operand banks only and the others static tiles only), read by the shared predicate and keyed by the used-core index (`CANONICAL_CORE_READS`); `hybrid_build_pool.py` carries the bindings onto the hybrid program; `hybrid_build_scheduled.py` refuses `residency_plan` with operand banks by name (the plan's units do not yet state operand cores). |
| `latency/` | `IRLatency` (IR topology tiers) and `ChipLatency` (packed-chip cycle scheduling) plus upstream closure; `depth_balancing` [C5] inserts identity relay chains on gap>1 intra-segment edges (unequal-depth fan-in, V6) with the loud gap-1 and dead-relay (strict-'<' exact-theta lattice, V9) guards; `core_graph.py` the orders of a core graph: the FIFO topological order the latency passes read and [F2] the keyed one (the ready core of the smallest key next, so the key order wherever that order is topological), the strongly connected sets (iterative Tarjan) and the condensation in keyed order, which the residency units' program order reads |
| `support/` | Shared mechanisms: activation/per-source scales and the buffer gauge `compute_node_buffer_scales` (`activation_scales.py`), bias compensation (`bias_compensation.py` folds; `negative_shift.py` residual bakes/stamps/IR transfer), core geometry, source spans, residual merge, scheduling (`schedule/`: the pass-budget helpers, `pass_cut.py` — THE graph core of what a pass boundary must carry, because a pass is a SPATIAL cut of the segment's core DAG and never a temporal one: every core runs its whole cycle window inside one pass, so membrane state never crosses a boundary and only spike rasters do. The cut is every edge from a core in pass <= p to a core in pass > p, which is NOT 'the last latency group' — halving a group across passes leaves the group's own INPUTS needed by the second half, and a wire read two passes later stays live in between, so carried wires carry a live RANGE and the buffer requirement is the peak overlap rather than the total (the register-allocation shape). It also owns the transfer vocabulary `VERBATIM`/`COLLAPSE` that `SpikingDeploymentContract.pass_boundary_transfer()` selects from: streamed execution has no interior transcode, so its pass boundaries replay the raster, while the windowed disciplines normalize timing at every boundary anyway and a pass costs them nothing. Its stage-level twin `pass_carry.py` answers the same question over the PACKED program's stages — `carried_outputs_by_stage`/`carried_wire_spans` (which wires a later pass of the same segment replays), `carry_census_from_spans` — ONE census for both completenesses, pure over `(node, width, produced_in, last_consumed_in)` spans; the record produces spans from its sealed hybrid stages (`carried_wire_spans` via the `pass_carry_census` wrapper) and a search candidate from its planned pass placements + wire-census adjacency (`carried_softcore_spans` [H2], same pass-membership rule the NoC estimator prices carried re-entry with) — carried/peak-live bytes with buffer sharing over disjoint live ranges, plus the E3 directional boundary bytes and `carried_wire_bytes`, which prices ONE wire under either discipline (a raster needs T bits, a count only log2(T+1) — the whole trade between the two). Both read one rule: a wire read by a later PASS of the same segment crosses under the run's discipline; a wire read by a later SEGMENT is a host boundary and always collapses. Duck-typed on `CutNode` so the graph core is testable without an IR; `cut_nodes_from_cores` is the adapter. Plus `bank_clustered_law.py` — THE allocation of resident cores to banks — and `pass_planner.py` [U1], the ONE pass planner (residency-first wherever the law composes, validated capacity split everywhere else; no operator policy knob) that the shape-only answers AND the hard-core builder both consume, so a scheduled platform is searched against the program it deploys and never a second schedule; the law DECLINES rather than guesses at its class boundary — an intra-segment dependency, a composition whose passes cannot be packed, or one that would move a bank off a physical core's ordinal (the residency deployment's `mark_bank_residency` verifies) all fall back to the capacity split, and the shape-only side sizes instances pre-elimination so it can only ever decline MORE than the builder; `pass_planner.resident_passes` is the residency LAW both sides read — pass 0 of a bank-clustered segment installs the banks and every later pass runs on them, while any other composition reprograms all of them unless the whole program fits the declared cores side by side, which the residency planner then pins (`residency_rules.fit_pins`, W03), and core init is credited to neither since a pass resets its cores' state either way; [E85/W03] the residency planner beside it: `schedule/residency_front.py` (phase fit, exact r* by bisection, the step function walked on demand so the floor probes only its bisection, a per-segment cap of `max_schedule_passes` planned rather than checked after; [F3 round] r* bisected on the exact feasibility of a plan, `residency_front_bounds.plan_exists`, without a front, and the floor's carry probed when a step is first read, so the stateless plan reads the front at r = C alone; the units' live sets are every unit boundary's cut width in one pass over the carried wires, `pass_cut.PassCut.cut_widths`) over `schedule/residency_units.py`'s units, each layer's TILE GROUPS (`packing/residency_tiles.tile_groups`: the specs that share a packed core, a dependency or a coalescing group), so a pass may hold part of a layer and the floor plans wherever a pass can hold one tile group; [F2] the units run in a program order (`packing/residency_tiles.program_order`: the layers of each segment ranked by a topological order of the layer graph, ties to layer order, the units in a topological order of the unit graph, ties to the segment, the layer's rank and the layer-order position, a strongly connected set of units one unit), which is layer order itself wherever layer order is a program order and runs a fused add's accumulator after the producer of its operand rows; the units state their carried spans, so a composition's plan census carries each boundary's crossings by the one rule the record and the candidate read (`period_census.boundary_crossings`: a wire read out after its producing pass and re-injected before its last consuming pass, however many boundaries it lives across), and [F2] their delayed reads (`pass_timing.delayed_reads`, at the fused latencies), so the plan census states the builder's replay of a carried producer once per delivery delay (`period_census.phase_replays`, the rule of `project_planned_passes`) as the record and candidate planes do, while the step function's carry stays E85's live set at every cut in both directions; `residency_front_store.py` is its front over one store of every position's front (one vectorized step per position, the pointer front's tie order), dispatched from 100 units; [F3 round, planner timing] the start positions of a phase ending at j form a window that only moves right, the near part (no excess) and the far part (excess (P_j - r) - P_i), each kept as a two-stack queue of merged fronts (the front of a window is an associative merge of its positions' fronts under one transitive dominance rule that keeps either store rule's winner), so a position merges a bounded number of fronts instead of scanning the window, the same store entry for entry (the queues are `residency_front_window.py`'s; [fix round] where the mean window is short, `residency_front_window.scans`, the store is built by the window scan instead, one Pareto pass over the window's entries per position, which costs less there than the merges, the same store entry for entry); the planner reads it through `planned_store`, which stores only the entries a minimal plan can pass through (`residency_front_bounds.py`: the least excess and the least weighted carry of every completion, sliding minima over the phase windows, bound each entry's best final carry from below, a weighted plan that keeps the budget bounds the minimal carry from above; both tests are monotone in the entry, so the best entry and the phases are the full store's; it is computed where its tables, qmax rows per weight, cost less than the windows it prunes, and a probe that reads only the best entry keeps the end's entries alone); a walk step is searched outward from the last step's r + 1 (that r's exact probe first, the step wherever the function steps at every r, then strides doubling on the decisions, then a bisection inside the bracket: the same r as a bisection over (r, C]), and a decision asks only whether a probed r carries less than the last step, which the bound decides alone where a weighted plan carries less or a weighted root bound exceeds it, else the store asked only for plans below the last step's carry; the pure-Python and vectorized fronts are `residency_front_reference.py`'s; `residency_rules.fit_pins` is the floor's pinned rule at r = 0, which pins a program whose passes fit the declared pool side by side on every plane, and [fix_c] `residency_rules.fit_rule_applies` names the plans the fit rule judges (U1 and every declared plan but the stateless reload baseline): where a plan's passes are not pinned whole and the program's unscheduled pack holds on the declared pool, that pack is the program, pinned, one pass per segment (`packing/hybrid_build_fit.fit_program` on the builder, `collect_noc_fragments` and `compute_mapping_stats` on the shape-only plane, each on its own packer); the packed floor (`residency_composition.compose_units`) is the smallest r from r* whose composition the declared pool admits, every r tried in order because admission is not monotone in r, and a pool that admits none, or a declared index it does not admit, refuses by name (`PoolAdmissionError`)), the scale-vector broadcast/anchoring SSOT (`scale_broadcast.py`: `spread_scalar` mean-folds without a host round-trip so device and dtype follow by construction; `align_scale_devices` / `concat_source_scales` anchor a parameterless root scale onto the model's device at the walk's joins — the ComputeOp fan-in and both concat mappers), the device-placement discipline SSOT (`device_placement.py`: `single_device_of` is the ONE device a model's parameters and buffers live on and raises `MixedDevicePlacementError` naming the split rather than answering with whichever tensor comes first — the `next(model.parameters()).device` idiom is only correct while the model is coherent, and a half-migrated model otherwise fails inside some unrelated kernel; `preserved_module_placement` restores a BORROWED module's parameter/buffer tensors exactly, which is what lets a pure analysis run an `IRGraph` `ComputeOp` — whose `params["module"]` is a live reference into the model's mapper graph, not a copy — without relocating the model), and the negative value-boundary policy (`negative_boundary.py` + the structural non-negativity predicate and wire-transparency classifier `op_preserves_wire_ratio` in `value_domain.py`, which also owns `value_domain_map` — THE wire/absolute domain classification every wire-currency consumer reads (a layout gather of both is MIXED, each element in its producer's currency, and is never a join: the `moves_elements_only` trait of the layout mappers, U-SC), and `heterogeneous_domain_joins`, the host ops whose fan-in carries two currencies at once and so have no domain until their gauge is established) — the SECOND sanctioned writer of `is_encoding_layer`, and a different decision from placement: with `negative_value_shift=off` a perceptron consuming a signed host boundary is subsumed forward regardless of `encoding_layer_placement`, so it only ever ADDS host placements after placement has been resolved. Also the generic host-op payload (`compute_modules.py`; `unwritten_call`, review round 15, refuses by name, `HostOpWriteError`, a host op of a call outside the declared operator set that writes in place an input another node reads after it, the inputs the converter keeps in `ComputeOpMapper.kept_inputs`, on its inputs themselves (review round 16, targeted pass: [changed: it handed such a host op a copy of each input every other reader of which reads it before the call, `ComputeOpMapper.cloned_inputs`; the call now runs after those readers, `Mapper.run_after`]); `read_after` is the identity on its first operand, the host op through which every reader after an observed write reads the written operand, ordered after the call by its other operands; `checked_copy` refuses by name, `HostOpAliasError`, a host op the converter guards as a copy, `ComputeOpMapper.copy_guard`, whose operand has other strides than the traced run's or whose result shares its operand's storage; `write_counter` is a tensor's version counter, an inference tensor's bytes (review round 16); `ComputeAdapter` evaluates its callable with bound tensors broadcast against the inputs by trailing alignment, never a forced leading batch axis, and in the traced argument order through `call_template.py`'s `ArgTemplate` of source, bound and literal slots — `partition_call` keeps the canonical layout `fn(*sources, *bound, *literals)` template-free, so an adapter in that order, or a commutative binary op swapped into it, keeps its pre-template state byte for byte, and an FX value the caller resolves at conversion time (`LiteralArg`, a static shape value) enters as a literal; `cat_per_sample` concatenates batched activations with batch-stripped bound tensors replicated per sample, `_cat_along` being its pre-template class-token form), `scale_wrapper.py` (the `ScaleNormalizingWrapper` peel, its own module so a measurement helper can unwrap without importing the gates) and `host_contributors.py` (the ranked `(label, params)` decomposition of WHO holds the host-side parameters — from a mapper flow or from a mapped IRGraph, deduped the same way each side's host total is — so an on-chip floor refusal names this model's real host units and the fraction `offload` would reach) [closure fix round, IE-3] `pass_carry.delayed_input_slices` sizes a delayed carried slice at its producer's width, the candidate's rule (`noc.fragments.delayed_carry_wires`) and G5 report 23.6's, also where a pass reads part of the producer [N2] `operand_form.py` (the operand form of a Contraction: batch, m, k, n and the axis permutations; the two lowerings B stationary and A^T stationary; `stationary_operand`: the cheaper where the choice is cost-only, ties to fewer bank cells then to B, the declared default B with both prices printed where it is function-bearing), `operand_price.py` (`lowering_price`, by the toolchain's own laws: G3's `price_write_terms` over a one-pass census of the cells the packer writes, every streamed instance holding its whole bank, with the declared write source, plus the streamed vectors at `e_dma_per_byte`; it reads the pipeline's `platform_physics_resolved` or the declared profile and overrides), `operand_lowering.py` (`operand_declaration` of the operand core type, `lower_contractions` over the mapper graph: replace, re-point, absorb followers; `product_choice` makes the stationary choice cost-only only where the declaration allows it and both operands are core-fed, so a host-fed operand (softmax's P) keeps B; `bank_resnaps` re-snaps a payload with no consumer groups, from a host producer, or from an operand product at another payload width, and `write_source: on_chip` on a re-snapping bank refuses by name; a spec outside the form keeps G1's host op, named `OPERAND_FORM_OUTSIDE`), `operand_write.py` (`OperandWrite`, the payload law: the identity on codes, or the per-bank re-snap). [CL3, merged at CL9 of integration pass 2] `period_census.py` (S0's seam) holds the one period rule of every plane, `rotation_rewrites(writing_passes)`: the runner loads each execution stage's cores from its core type's first core (R3), so two or more passes that write rewrite their unkept cores every period and a lone writing pass is never displaced (interaction finding 4, option (a)); G3's `deployment_record/build/write_census.py` and G5's plan census read it, so a fit is resident only where an executed residency plan pins it. `schedule/residency_units.facts_period_census` turns any plan step's facts into S0's `PassPeriodCensus`: the unit facts of `plan_period_census` (which calls it) or a plane's composition, whose passes carry the cores that plane packs, counted in physical tiles as the record and candidate planes count them (a fused core counts its members; the explore integration's seam O); CL3 (d) compares the record plane with it at the executed step and with the candidate plane. [exactness review F2 and F3] A residency plan is composed beside executed lanes of every class (the units follow the layer graph) and beside dynamic operand banks: the planner states, per packed core, the cells of the operand-bank regions it holds (`packing/residency_tiles.producer_cells`, `ResidencyUnits.producer`, the builder's `ir/dynamic_bank.operand_cells_by_core`), and `residency_pins.py` holds the one pinned rule of every plane (`pinned_tiles`, `pinned_cores`, `pin_passes`, moved from `schedule/residency_units.py`, which re-exports them), which never pins an operand core and never counts its tiles as pins, so W counts them every period; the step function's fronts admit a phase at r only where it holds at most r operand tiles (they rotate), and the plan census states each pass's producer cells (written every inference, resident or not) apart from its static cells, as the record plane does; an operand bank's instance reads the host op that writes its payload (`ir/dynamic_bank.payload_sources`), which the program graph (`residency_rules.ProgramGraph.of_ir`) and the depth segments (`packing/schedule_residency_plan.depth_partition`) count among its producers; the declaration doors refuse a residency plan only on a chip that packs per axon (`config_schema/registry/core_type_doors.platform_residency_errors`, G2: the plan plane does not read the sign-split rows). [U-TGAUGE4] `gauge_placement` also holds the placement hook's premises and forms (`holds_channels`, `channel_form`, `reshape_gauge`) and `fold_per_input`: a core's fold of a source gauge that is no one per input, held per input where every element of an input channel shares one gauge, else [U-PFOLD] one row per core position (`transformations/perceptron/position_fold.py`; read in the reader's own input order, a convolution's by its channels, never by the vector's length; a convolution's rows are its patches' folds by its own patch gather over the input grid the stamping walk names, `sample_shapes`); `activation_scales` lays a host-run perceptron's per-channel scale out per element of its output along its channel axis; `gauge_channels.wire_gauge` and `same_gauge`: a wire value's gauge per element from the placed table, a layout's one value where the boundary table's scalar is another producer's (one gauge read through two float32 tables differs by a few units in the last place).. `conversion_groups.py`: `readout_law.conversion_rows`, the rows of a tile that one conversion sums, and its door rule (every core type has that many rows) |
| `verification/` | Layout verification services, capacity checks, hardware suggester, on-chip fraction/majority metrics, wizard verify. The static placement-capacity gate runs on the PRUNED graph, so `capacity/estimate.py` bounds cores from `compacted_core_extent`. The on-chip gates MEASURE the encoder marking a flow already carries and never rewrite it: `onchip_fraction._build_flow` converts a torch module under the requested placement and the deployment's own conversion (`platform/packaging_contract.py`'s `DeployedConversion`, `deployed_conversion_of(plan, config)`: the packaging contract and leaf decomposition the Torch Mapping step converts with; a torch module without one is refused by name, `ConversionUnstatedError`), but for a model that is already a flow it requires (`require_resolved_encoding_placement`) that the flow was born under that same placement — re-marking there would erase the host placements `support/negative_boundary.py` added after birth, and reading an UNRESOLVED marking is exactly how a placement no-op stayed silent. Both floor refusals name the host units they actually measured, ranked, via `support/host_contributors.py`, and quote what `offload` would reach — never a canned op list, and never "offloaded" for host placement (`offload` maps the encoder ON CHIP) [closure fix round, CL-SG] the GUI hardware-verify route, `LayoutMappingRequest` and the wizard's hardware suggester walk the layout at the declared pool's `rows_per_input`, so on a per-axon pool they pack two rows per input, [U-AX] the upper bound (`physical_rows`) of the deployed rows the search candidate and the runtime plan, since they read no weights |
| `export/` | Chip export (`cpp_chip_model` emission) and IR quantization verify for simulation. [E1] `chip_quantize`'s mapping-time fallback grid (a core with no trained `parameter_scale`) is one per perceptron, on the largest magnitude over every core and bank of it (`_untrained_perceptron_peaks`), as the trained lattice is, so the IR's tiling at the declared geometry never changes a perceptron's integers or threshold; a core without a perceptron (a relay) keeps its own. The rule holds under both declared scale rules (the integer lattice's `floor(q_max / peak)` and the fractional rule's `q_max / peak`), at each core type's own width (WI-5g binds a perceptron's cores and banks to one width), and a bank bound to a payload (N2) sets no grid. [CL-SG] `sign_rows.py` is the per-axon sign gate the pipeline's mapping entry runs on a per-axon pool (`build_hybrid_mapping_for_pipeline`): every used row of a core declaring `weight_sign_granularity: per_axon` carries one sign, and its magnitude fits a sign and a `(weight_bits - 1)`-bit magnitude, so the q_min code is refused by name (`SignRowsError`), never saturated [N2] `law_grids.py` keys grids by (perceptron, consumer group): each group its range and width, a union of different widths refused by name; `law_solver.py` solves per-column output grids, a ReLU floor, and a bound core's accumulator bound from its payload width; `operand_laws.py`: each bank's payload step (its producer group's step, or its own re-snap grid, always at the bank's `payload_bits`: a producer grid of another width refuses by name), its instances' threshold 1 / (payload step x absorbed scale), the ReLU floors and the bank stamps. `odin/`: a declared constant-step leak goes into every used neuron word (`feasibility.check_leak`: at most 127; a shift is refused), and the time reference that applies it, one behind each step's events, reaches a core only once its window has started (`program.LEAKS_FIELD`). `odin_gen/` refuses a leak. |
| `lanes/` | [WI-5e, W08] On-chip arithmetic lanes of value-domain chips (`onchip_arithmetic`): the lane plan, IR fusion (`lanes/ir/`), lane grids, solver and stamp (`lanes/law/`), the model's lane ends and the output stage priced beside each point (section "On-chip arithmetic lanes") |
| `onchip_attention/` | D5 research frontier: attention/LayerNorm on-chip mappability verdicts; not in the deployment path |
| `capability/` | [N9] Requirement census: `requirements.py` is THE op-kind-to-capability-class table (G grouped conv, S static-linear lowering, D dynamic-operand product, the arithmetic-toggle lane L A E P C, W wiring, X T R; host-only kinds with their named reason, among them `mask`, a boolean mask and the select it drives, in any operand structure; an unknown kind refuses by name, `UnknownOpKindError`; its grouped-convolution row is the one G1's conversion predicate `core_lowering_requirement` reads, CL4); `op_kinds.py` reads an IR node's kind from its payload and operand structure (a `Contraction` by `op_type` and `operand_roles`; an operator with no rule refuses by name); `ladder.py` declares C0-C6 and places an IR at a level (a requirement subset of the declared set and every producer on chip; crossbar kinds need only their classes; wiring is transparent off chip; D reported with an on-chip write-back and with a host payload write); `census.py` counts per level host ops, the in-order and the dependency segmentation (`layout/segmentation.py`), boundary bytes (`boundary.py`, sized by `pass_carry.boundary_transfer_bytes`), host MACs through `count_host_ops` only, the cores' MAC floor (cells fed by a value) and the MAC-carrying ops the MAC SSOT counts 0, lane work and dynamic payloads; `mac_split.py` decides which MAC fields a row states (absent with a named reason, never wrong: an estimator total below the core floor, host counters that disagree, an uncounted product); `pricing_inputs.py` is the `Quantities` field map and `level_period_census` (S0's `PassPeriodCensus` of the unbounded-core identity program by the executed rotation, `period_census.rotation_rewrites`, its rule in the label); `level_schedule.py` places a level on a declared core and packs it on a core budget (`prepare_level` once, `.schedule(C)` per budget: greedy passes per neural segment, each core cut into tiles under the target's coalescing and splitting permissions, a dynamic product's stationary operand in producer-written tiles, the carried width at every pass cut); it states pass rows only, and the deployment record's level plane prices them under G3's one period rule (CL4); `member.py` adds the stage-2 verdict (`probe_witness_conversion`, column "fp64 agreement (max relative error)"; an agreement carries every stage `probe_stages` requires, a refusal is named by its root, a measured mismatch is marked, never a refusal, and a comparison the reference cannot decide is refused as `ReferenceUndeterminedError`, never a mismatch) and both MAC counters, which agree on every row since G1's `input_shapes` rule (a disagreement is `mac_counters_disagree` on any IR, CL4); the verdict and the census conversion read one `decompose_leaf_modules` key, so a decomposed attention member gets rows. Rows C1-C6 are labelled a requirement placement on the toolchain IR (no lowering yet). [N2] `op_kinds.py` reads an `OperandWrite` host op as the `payload_write` kind. |

## Negative value boundaries

A host `ComputeOp` feeding a neural segment crosses a value->spike boundary,
and the `[0,1]` spike-encode clamp is the only lossy operation there. Two
mechanisms make that boundary lossless, selected by `negative_value_shift`
(`support/negative_boundary.py`):

- **on (default)** — `apply_negative_value_shifts` derives a calibrated
  per-channel positive shift `s = max(0, -min)` and pre-corrects the consuming
  perceptron's bias (`B - W*s`), so the next activation absorbs the shift
  exactly. Mapping structure is unchanged. A `ComputeOp -> ComputeOp` seam has
  no bias to correct and fails loud.
- **off** — `subsume_forward_negative_boundaries` moves the consuming
  perceptrons onto the host (`is_encoding_layer`) until a node that
  structurally cannot emit a negative value absorbs the range (ReLU, LIF, a
  non-negative clamp: `value_domain.produces_nonnegative_values`). It changes
  no weights; a host op that absorbs nothing is crossed, since it clamps
  nothing either. Leaving no on-chip segment fails loud.

`apply_negative_boundary_policy` runs the chosen mechanism and then re-checks
`lossy_negative_boundaries` from the calibrated minima: a negative boundary
that an on-chip segment would still encode raises. Silent clamp corruption is
therefore not authorable from either position. Both mechanisms share one
calibration (`calibrated_compute_op_minima`) and inherit its coverage caveat -
a boundary that stays non-negative on the calibration set but dips below zero
on unseen data still warns at runtime (`warn_once_lossy_negative_clamp`).

## Declared value grids (Wave 2 WI-5a to WI-5d)

Four declarations, each absent by default (the program is then byte for byte the base's, pinned by
`tests/unit/mapping/test_value_grid_identity.py`). `support/grid_declarations.py` holds their vocabularies and
readers: `ParameterGrids` (`weight_scale_rule: fractional`, the scale `q_max / max|w|` instead of its integer floor;
`bias_resolution: law`, the bias kept real until the readout law rounds it; and `register_bias`, a run fact rather
than a declaration (U-WQB): the two-scale projection's on-chip register route codes the bias on the weight lattice,
so `export/chip_quantize.py` spans each bias register over its own codes, `support/bias_rows.bias_register_span`,
never narrower than a stamped ratio), `projection_grids` (the Weight
Quantization refusals: law bias with two-scale, law bias without an on-chip bias, `GridDeclarationError`) and
`identity_output_law`. `support/quantizer_state.py` reads `quantizer_state` (a JSON map keyed by FX node name,
checked against its sha256): per perceptron a readout range and, at a segment entry, a `DeclaredBoundaryGrid`
(scale, offset, nearest or floor rounding, code range); `perceptron_fx_names` names a perceptron by its owning
mapper's FX node; `verify_declared_state`, called by `install_boundary_grids`, refuses a program whose grids or
ranges are not exactly the declared map's (stale or unread, `QuantizerStateError`); [U-BRANGE2 (d)] its schema and
loader are `support/quantizer_state_schema.py` (every site the toolchain calibrates has a key, the checkpoint's
trained-grid inventory refused by name where a grid has no site) and the operand banks' and consumer groups' sites
`support/quantizer_state_banks.py`. A perceptron whose output training does not round is declared `unrounded` (alone:
no range, offset or groups): its quantizer is inert, its cores write their exact accumulators under the identity law,
the lane plan leaves the add or clamp that reads it on the host, and a core that reads it refuses by name
(`export/output_law.declare_unrounded_readouts`, `identity_indices`). `support/trained_state.py` writes the map of a
network trained with one grid per lane from the trained grids and the lane plan: each grid where its lane ends, a pool
lane's offset with its range, and every value unrounded that a host operation reads before training rounds it.
A grid that training places behind an operation on the host is declared there (`host`, `support/host_grids.py`), and
the host rounds the operation's output on it: `ComputeOpMapper.round_output` holds the grid, the model's forward applies
it, and the IR's payload is one kernel of the operation and its grid (`GriddedHostOp`, `support/gridded_host_op.py`),
so every executor, the per-sample evaluation and the static check's host condition cover the rounding as a part of the
operation. Where every reader of the value is a segment entry on the same grid, the entry is the grid's place and the
host rounds nothing. A trained grid without a place is refused by name by the writer. A map that rounds on the host or
leaves a readout unrounded states every trained grid's sites (`trained`), and the loader refuses one that does not. The
host-chip boundary census (`support/host_boundary.py`) counts each rounded element read and written once more in host
memory, off the model's grids or, on a shape-only walk, off the declared map (`host_grid_names`). The rounding is a part
of its operation's dispatch and has no MAC.
[U-BRANGE2] The range rule's sources, search, per-call arithmetic and signed
bounds are `support/range_rule.py`, `range_search.py`, `range_calls.py` and `range_bounds.py`; the drive site's rule
`support/drive_rule.py`; the grid each reader reads and the unions read together `support/reader_grids.py`.
`export/entry_offsets.py`
folds an offset grid into the integer law: `M_o = rnd(2^s o / (θ Δout))` per column and the core's bias
`B - M_o Σ_i W_i` over its host rows, exact integers, so a conv's border positions differ and the model's stamp
(`law_stamp._channel_law` undoes the fold per core and carries `OFFSET_MULTIPLIER`) reads the same integers.
`export/output_law.py` solves the identity output law (`M0 = 2^(mult_bits - 1)`, shift 0, no clamp: exact
integer logits) on the cores that write program outputs (`ir_output_perceptrons`, which must be the model's
`model_output_perceptrons`; a read output refuses by name, `OutputLawError`). `export/chip_quantize.py` takes
`grids` (a fractional trained scale deploys as is, a law-resolution bias stays fp64) and
`export/law_solver.py` reads both declarations from the platform constraints.

## On-chip arithmetic lanes (Wave 2 WI-5e, W08)

`lanes/` realizes the lane subset of N3 when a value-domain chip declares `onchip_arithmetic` (classes L, E, P;
`lanes/declaration.py` parses it and refuses the toggle's unbuilt classes, E or P without L, and malformed lane
blocks by name) and the program is on the integer path (`readout_law`; a float value program on a lane chip keeps
its host ops). Absent, every program is byte for byte the base's. One plan, three consumers: `lanes/plan.py`
decides on the mapper graph which host ops a lane absorbs (ReLU as the clamp of the producing perceptron's law, a
two-tensor add fused into the perceptron it alone reads with the other input as operand, an average pool over an
on-chip value as a requantizing reduction; `lanes/forms.py` lists the payloads, each a subset of a G7 op kind);
Boundary Quantization reads its absorbed set (`segment_entry_perceptrons(on_chip=...)`), Readout Law installs the
lane ends (`lanes/model_lanes.py`), and the law hook fuses them (`export/law_solver.install_readout_laws` dispatches
to `lanes/install.install_lane_laws`; both solvers share the law's declared parameters, multiplier rule, bias read
and refusals in `export/law_rules.py`, which `law_solver` re-exports). On a lane chip's DAC an unsigned declared entry
grid is the unsigned lane grid of its bits (`DeclaredBoundaryGrid.unsigned`: `step = scale / (2^b - 1)`), so an entry
scale and a lane's readout range mean one thing. `lanes/ir/fusion.py` removes the absorbed ComputeOps and rewires their readers
(`lanes/ir/rewire.py`), gives each fused add's accumulator columns one operand row each (`lanes/ir/operand_rows.py`:
zero crossbar weights, before any bias row; a weight bank gains its rows once; a pruned, psum or coalescing core is
refused by name) and turns each pool into 0/1 reduction cores with `theta` the window size (`lanes/ir/pool_cores.py`,
owner key `lane_owner`), refusing a planned op the IR cannot fuse (`LaneFusionError`, `lanes/ir/refusal.py`). [U-L]
Every core the fusion inserts (a pool lane's, a reduction's) gets a layout record of its own (`lanes/ir/layout_records.py`:
its extent and its level in the fused program, appended to `IRGraph.layout_softcores`, the core marked
`lane_law.INSERTED_RECORD` because the walk's records predate the fusion), so position multiplexing (W02) and its
pipelined form (U-F4) order and run a pool lane's cores; the planner's one source of order facts per segment and the
runtime soft core's residency class (the source-perceptron proxy) still tell the walk's records apart. [U-L2] Declared
`reduction_core_banks` (a cost-only decision under position multiplexing), a pool lane's window groups of one 0/1
matrix over one producer grid become the instances of one shared bank (`lanes/ir/reduction_banks.py`: one bank per
distinct pattern and producer lane owners, numbered after every bank the program holds; the instances' solved laws are
checked equal, refused by name otherwise), so W02 serves them in turn on one copy and their records state the bank; the
shape-only walk applies the same rule (`WalkBanks`). A reduction's reduced cores keep their own weights. Fusion
finds each absorbed op by its call site (`lanes/ir/call_sites.py`), never by its payload alone: the IR op carrying the
site's payload under the site's name, so one module called at several sites (an activation a block calls after each of
its sums) gives each site its own role; an unnamed site is told by its payload, and one its payload does not single out
is refused by name. An
average pool its perceptron alone feeds, on an open lane (no add, no clamp yet), is that lane's producer-side
reduction (D11, `PerceptronLane.reduce`): `lanes/ir/reduce_cores.py` replaces the producer's cores by reduced cores,
each pool output stacking its present window instances' rows on the producer's own weight codes (every code stays on
the weight grid), `theta` the window size times the producer's (`lane_producer_theta`), the bias once per present
instance, one rounding for the pooled value (a clamp may follow); a pruned, partial-sum or coalescing producer is
refused by name, and the model's stamp sums the perceptron's accumulators over each window (`lane_reduce`) before the
law per pool output. `lanes/law/lane_grids.py` gives
each lane owner its grid (unsigned codes `0..2^b - 1` on a clamp or declared offset lane, else the symmetric grid)
and each core its accumulator and operand grids; `lanes/law/solve.py` solves `y = clamp(rnd_s(M0 f_adc(acc) + M_1 q +
B), lo, hi)` (one shift for `M0` and `M_1`, the operand's and output's offsets in `B`, the input offset folded per
core), equal to `solve_core_law` integer for integer without lane clauses, and [U-LMP] `lanes/law/multiplier_paths.py`
refuses by name a law whose shared shift loses a multiplier path (one at 0, or a starved path whose rounding moves an
output by more than half a code over its reach); `lanes/law/stamp.py` stamps the per-channel
lane laws on the model (and each pool lane's `PoolStamp`). `ir/lane_law.py` is the carrier: `LaneLaw(CoreLaw)`
adds `input_offset`, `output_offset` and one operand per column (`operand_row`, `operand_m`, `operand_step`,
`operand_offset`), keeps every column operation, shifts its operand rows by a placement's axon offset in
`merge_core_law`, and pickles through its own builder, so a `CoreLaw`'s bytes and digests are unchanged.
`lanes/output_stage.py` (W08) counts a program's output stage with G7's census: lane work (executed by the fusion,
or a requirement placement at the declared classes, labelled estimated, when the lanes do not run), host boundary
bytes and host round trips; Soft Core Mapping seals it into the record through its fragment. A program with fused adds
states the least bits an output multiplier keeps (`multiplier_paths.least_multiplier_bits`, field `multiplier_bits`, one
printed line): `M0` and `M_1` share one shift, so the smaller of them holds fewer than `mult_bits` bits, and a wider
declared `readout_law.mult_bits` adds its further bits to both. `planned_lane_ops`
counts the same lane work on the mapper graph (the lane plan and its traced shapes: a clamp's and an add's output
elements, a pool's requantized outputs, as the fusion counts them) for the candidate plane.

**Exactness rules from the lane review (`11_wave2/lanes/review_exactness.md`).** A fused add's accumulator must
read on-chip values only: a perceptron that reads a host value (the network input or a host op, a segment entry)
snaps its rows on its entry grid per core, which a core-fed operand row does not share, so the plan keeps its add on
the host (`plan_lanes`, `reads_on_chip`; the other input may hold the add) and the fusion refuses such an
accumulator by name (`_Fuser._refuse_host_fed`). The operand must not come from a later stage either (`in_one_stage`):
a host op between the accumulator's perceptron and the operand in execution order ends the perceptron's stage, so the
add joins the other input's perceptron or stays on the host. Inside one stage the accumulator may precede its operand
(`proj(x) + f(x)`), and the pass planner must then run it after the operand: the walk's layout records predate the
fusion and do not order that read, so a segment whose records run an operand no earlier than its core
(`support/stage_order.records_order_operands`) takes its order facts from the fused program, as a segment with inserted
cores does, on both planes (`packing/segment_specs`, `scaling_ladder_lanes.builder_specs`); `IRLatency` counts the operand
reads. A program that would read a value no earlier stage produced is refused by name (`StageOrderError`,
`support/stage_order.py`) when it is planned (`compute_mapping_stats`, with the wire census), when it is built
(`build_hybrid_hard_core_mapping`) and when it runs. A neuron-split fragment keeps every parent axon but turns the
sibling columns' operand rows off (`packing/softcore/fragments.sibling_operand_rows`; their weights are 0), so no
executor decodes a sibling's operand on the fragment's grids. An offset fold re-solves the integers that read the
bias from the folded one per channel, not per core (`export/entry_offsets.refit_folded_laws`, verification
`11_wave2/lanes/verify_report.md` N1): a conv's position cores hold different folded biases at padded borders, so every
core carrying one channel (`law_stamp.channel_keys`; on a lane program `lanes/law/stamp.lane_channel_keys`, the
stamps' own grouping: a perceptron's channel, a pool lane's channel, a reduction's output) takes the largest
narrow-ADC step exponent of a symmetric law and the largest identity no-clamp bound, and the 2^53 bound adds a lane's
operand term per core. Pruning never drops a row that reads a host value through an entry grid whose value 0 snaps
to a nonzero value (`pruning/boundary_policy.offset_grid_exempt_rows`), and a pruned lane program beside an offset
lane grid whose 0 is no code is refused by name (`lanes/law/lane_grids.PrunedOffsetGridError`), decided by the
lane's own rounding and clamp (`LaneGrid.zero_value`: an offset that is no whole number of steps of the stored
range, or whose code lies outside `0..2^b - 1`). A law bias on an always-on axon row is refused by name in
`quantize_ir_graph` (`refuse_law_bias_rows`), a channel whose cores carry two laws at the stamp
(`LaneStampError`, `law_stamp.ReadoutLawChannelError` on a lane-free program, each naming the fields that differ),
and a core type wider than 16 bits stores its codes in int32 (`export/chip_quantize.code_dtype`). Each fused-add
core records its operand rows' axons (`ir/lane_law.OPERAND_AXONS`: an owned core's own rows, a bank position core
its bank's whole block), carried by its soft core and every fragment and summed on the hard core it lands on; the
crossbar census subtracts them (`crossbar_utilization.CoreOccupancy`: the operand is the lane's operand port, priced
as lane work, not as cells, MACs or programming bytes), and the output stage names the residual array overhead.

## Lanes beside per-axon sign, operand core types and pruning (Wave 2 integration)

From the lanes integration (fragment `11_wave2/integration/lanes/arch_fragments.md`) and the N7 consolidation step.
`lanes/declaration.lane_operand_conflict` states why executed lanes (`onchip_arithmetic` classes on the integer path)
and an operand core type (N2) do not share a chip on this tree (the lane law solver binds no operand bank's payload
grid, groups or stamp); the doors, `support/operand_lowering.operand_declaration` and
`export/law_solver.install_readout_laws` read it. `lanes/law/lane_grids.assign_lane_grids` keys each lane owner on N2's
grid key `(owner, 0)` in the one union-find of `export/law_grids`. `packing/softcore/sign_split.physical_law` is a split
core's lane law in its physical rows (each fused operand row on the first physical row of its origin), passed by
`HardCore` to `ir/core_law.merge_core_law` (`law=`); soft cores keep laws in logical rows.
`packing/type_binding.refuse_typed_multi_pass` (moved from `hybrid_build_scheduled`): a segment of several passes on
cores bound to their type's width refuses by name. `export/law_solver.solve_ir_laws` takes N2's grids and floors and
the lanes' real bias and identity outputs in one call; an identity output whose operand product absorbed a ReLU refuses
by name (`OutputLawError`).

**Pruned offset readers (consolidation N7).** Beside an offset grid whose value 0 is `k` whole steps of the reader's
input grid (`export/entry_offsets.whole_step_code`, the grids' own test of value 0), the offset multiplier is
`M_o = k M0` (`entry_offsets.offset_multipliers`), so a row reading value 0 adds exactly 0 to the accumulator; the plain
solver's fold leaves out a bank slice's pruned rows (`entry_offsets.host_row_weight_sums`, as the lane fold does);
compaction records the per-column magnitude of the rows it drops (`pruning/pruning_apply.record_dropped_rows`,
`PRUNED_ROW_MAGNITUDE`), which the reader's accumulator bounds include (`entry_offsets.offset_reader_bounds`); and a
reader whose ADC rounds or clamps the dropped rows' term is refused by name
(`entry_offsets.refuse_inexact_offset_readers`, `PrunedOffsetReaderError`), at the end of both law solvers.

## Core types with their own weight bits (Wave 2 WI-5g)

A core type of `cores` may declare `weight_bits`, the width of its cells, and `layer_core_types` is the layer-to-type
rule (`[{layers: [FX-name glob, ...], weight_bits: b}]`): the perceptrons a rule selects (and pool lanes, by their op's
FX name) run on the types of width `b`, the others on the types of the platform `weight_bits`. Without a width on any
type and without the rule nothing binds, byte for byte. `support/core_types.py` reads the declaration
(`CoreTypeBinding`; refusals by name, `CoreTypeBindingError`: a rule naming a width no type declares, a glob matching no
layer, a layer two widths select, a default width without a type, typed widths on spiking cores or float weights),
stamps each perceptron's width (`install_layer_weight_bits`, read by Weight Quantization through
`transformations/quantization_bounds.layer_weight_bits`), binds every IR core and bank to its layer's width
(`bind_core_types`, before quantization and again after the law hook for lane cores) and checks every bound core's
weight codes against its type's grid (`check_core_codes`). `export/chip_quantize.py` quantizes each core and bank on its
own width's grid and the law stamps (`export/law_stamp.py`, `lanes/law/stamp.py`) read each perceptron's.
`packing/type_binding.py` is the packers' side: the canonical predicate refuses a hard core of another width
(`binding_admits`, also in the split into a used core, and `weight_bits` is a canonical core read, so the state index
keys on it), `HardCoreMapping.map` packs each width's soft cores from that width's unused cores only
(`binding_classes`; a typed chip with unbound cores, or the reverse, is refused by name), fused and split cores keep
their width, and a multi-pass plan on typed cores is refused by name (`hybrid_build_scheduled`: the pass planner plans
shape-only specs against one core budget, blind to each type's width). The layout packer and the capacity dry run
stay width-blind (a bound on the declared cores, not a placement).

## Builder segments, delayed carry slices and the value NoC census (Wave 2 closure)

One program order decides the builder segments of both planes. The walk holds it (`LayoutIRMapping.program_order`: the
order the nodes were emitted in, but for a node that `run_after` moved, today a product's payload write). `IRMapping`
hands its IR's nodes over in it, which `partition_ir_graph` cuts at the host ops, and `residency_rules.spec_runs` and
`ProgramGraph.of_walk` read it on the shape-only walk. A node is moved only there, never in one plane's node list: a
write that runs between two tiles of the layer it reads splits that layer in two segments, and a plane that keeps the
write where it was emitted plans one segment less per block (ViT-Lite-7/4 with attention on operand cores at 29 cores:
1,493 passes, 86 of them writing, against 1,500 and 93 built). The walk records the moved nodes alone, so a program that
holds its walk is unchanged where nothing moves.

From the closure unit's step 1 (G5 IE-1 to IE-3, KA-G3-1). `noc/fragments.py`: `LayoutNocFragments.runs` holds, per
spec, the builder segment (IR run, `support/residency_rules.spec_runs`) the passes were planned in;
`collect_noc_fragments` sets it from `runs=`, the walk's program graph or [fix_b] the wire census's `spec_runs`, and
leaves it None for a caller that passes none of them (the specs' depth segments, as before) and under a declared
plan whose composition the fit rule does not replace (it plans on depth segments). `spec_segments(softcores, runs)` is the one reading of a spec's segment
for every consumer of the fragments: `execution_stage_latencies` (with the wire census, a pinned pass at its pinned
span), `execution_stage_placements(runs=)` and `delayed_carry_wires` (the fragments' own runs when none is given).
`support/schedule/pass_carry.py`: `delayed_input_slices(stages)` names, on a built program, each carried input slice a
pass reads beyond its first slice of that producer (one per delivery delay, `packing/pass_timing.py`);
`carry_census_from_spans` counts such slices (`extra_in=`) as extra boundary-in crossings at the producer's width, so
`pass_carry_census` (the record) and the candidate census (`delayed_carry_wires`) count the same crossings;
`carried_softcore_spans(segment_of=)` reads the fragments' segmentation. `packing/pass_timing.py`:
`executed_core_latencies(hcm)` gives each hard core's executed latency (`ChipLatency`, pins honoured) and restores the
stored latencies, so `off_clock_readers` (the plan-time nevresim clock refusal, run by the hard-core mapping step) never
rewrites the built program. `noc/value_traffic.py`: `stage_value_noc_wire_hops(stages, cores_per_tile, mesh_height)` is
the built program's value NoC census (per neural stage, every distinct (source core, neuron) a core reads from another
core of the stage, over the XY hops of the SANA-FE geometry), the record twin of `value_noc_wire_hops`.
`verification/verifier/mapping_verifier_types.py`: `MappingVerificationResult.runs` (filled by
`verify_soft_core_mapping` from its walk); `layout/layout_plan.build_layout_plan` passes it to `verify_hardware_config`.

## Batch-free values, columnar axon sources and functional weight-op MACs (Wave 2 coverage W6 to W10)

From the Swin unit (coverage W6, W9 and W10; fragments `11_wave2/swin/arch_fragments/mapping.md` and
`11_wave2/swin/w910/arch_fragments/mapping.md`). No new direct child; new files `support/batch_free_value.py` and
`support/spike_source_columns.py`.

`support/`: a bound slot of a `ComputeAdapter` may be a module instead of a tensor, called at every call, its value the
bound operand (W6: `batch_free_value.BatchFreeValue` runs the traced operators computing the value, in eval mode, from
its own copy of the state they read, and returns the stored form of a bound tensor); `call_template.BoundArg.value`
carries such a module through `partition_call` (`CallPartition.computed`, `CallPartition.payloads()`).
`batch_free_value.deployed_payload` is the deployed program's form of a payload: an adapter with a `BatchFreeValue`
slot gets a copy whose every such slot is its value at lowering, a frozen bound tensor; any other module is itself.
`mappers/`: `ComputeOpMapper._map_to_ir` emits `deployed_payload(self.module)`, so the IR's host op holds a batch-free
operand as a constant while the converted model keeps computing it (gradients reach its state); every other IR is
unchanged. `support/spike_source_columns.py` (W9): `SpikeSourceColumns` holds a core's per-axon spike sources as three
columns (`core`, `neuron` int64, `flags` uint8 with the packed pickle's bits), 17 B per axon against about 104 B for a
slotted `SpikeSource` and its neuron int; it reads like a list of `SpikeSource` (an index gives a read-only
`ColumnSpikeSource`) and like the object array a segment's output sources were, rewrites whole (`remapped`, `padded`,
`concatenate`, `assign`), and its spans and packed pickle payload equal `compress_spike_sources` and
`encode_spike_sources_packed` of the same sources. `PlacementNeuronMap` is the hard-core mapping's `(soft core, neuron)
-> (hard core, neuron)` map held per placement, a `Mapping` equal to the per-neuron dict it replaces, with a vectorized
`lookup`. The forward-MAC SSOT (`module_macs.py`, W10) counts a host op evaluating a product in functional form
(`F.linear`, `matmul` in every spelling, `mm`, `bmm`, a two-operand `einsum`) at every output element times the extent
the call sums over, its operand shapes read through the adapter's own argument template on meta stand-ins, so
`count_host_ops` and `estimate_onchip_fraction(metric='macs')` both count Swin's projections.

`ir/`: `IRSource` is a slotted dataclass (W9, 48 B per object instead of 152 B); a legacy instance-dict pickle still
loads (`__setstate__`). A materialised view's sources share one int object per index value
(`layout/cell_encoding.shared_indices`). A deferred `LayoutSourceView` runs its one program of structural operations in either of two encodings (`CellEncoding`): `IRSource` objects, or int64 cell codes (`ir/source.cell_codes`, `node_id * 2**32 + index`) that the view keeps once made, so the wire census (`noc/wire_census.source_cells`) reads a view's cells without objects and pays for each producer's outputs once, however many of its slices the walk reads. A gather plan (`gather_plan.py`) holds int64 index columns built in
one vectorized pass. `packing/`: the identity build (`build_identity_hybrid_mapping`, `_flush_neural_segment(identity=
True)`) builds every soft core's axon sources and the segment's output sources columnar
(`neural_segment_to_soft_core_mapping(columnar=True)`, `neural_core_to_soft_core(columnar=True)`); compaction
(`softcore/compaction.py`), `HardCore.add_softcore` and `HardCoreMapping._finalize_sources` rewrite columns whole with
the same values as their per-source loops; a packed build keeps lists. Under per-axon sign
(`softcore/sign_split.split_soft_core`) a columnar soft core's physical rows take their origin's entry
(`SpikeSourceColumns.take`), so the split core stays columnar (the seam the Swin integration fixed); a listed soft core
duplicates each pair's second source as a distinct object, as before. `latency/`: `ChipLatency` (`latency/chip.py`, W9)
reads each core's axon sources once per instance as five arrays (`_source_arrays`: core, neuron, off, input, always
on; a columnar core's own `SpikeSourceColumns.source_arrays`), and its delays, shiftable classification, consumer map
and latency invariant read those arrays (`_arrays`, `_live_source_cores`).

## Neuron split, position multiplexing, plane parity and physical tiles (Wave 2 pack)

From the pack unit (WI-5f, W02, W04 and its fix round; fragments `11_wave2/pack/arch_fragments/mapping.md` and
`11_wave2/integration/pack/arch_fragments.md`). No direct child of `mapping/` is added, removed or renamed.

**Neuron split before axon coalescing (WI-5f).** `packing/greedy/split.py` `_try_split_into_fused`, the engine's last
decision before its refusal in `greedy/pack.py`: a soft core wider than every core and holding more neurons than every
type that can coalesce its axons is cut at the neurons of the widest coalescing type whose fused core accepts the window
(`_Window`, checked before any split is made), the fragment is placed on a fused core of ceil(a / A) cores and the
remainder returns to the queue. It runs only where the engine raised before, under `allow_neuron_splitting` and
`allow_coalescing`, so every program that packed before packs as before (the oracle
`tests/unit/mapping/packing/reference_engine.py` carries the same branch). Fragments keep their bank and neuron window
(`bank_neuron_slice`); `support/schedule/schedule_split.CapacityBound` counts such a core as ceil(n / N) x ceil(a / A)
cores, under declared coalescing only.

**Token-wise linear layers.** `layout/ir_mapping/`: a linear layer over several positions registers one bank per output
tile (at most `max_neurons` columns, whole fan-in; `banks._fc_bank_tiles`), read by every position, as a convolution
does. A fan-in above one core keeps this rule: its cores fuse under declared coalescing, and without it the layer
refuses by name (`WideFanInUnsupportedError`). A layer of one position keeps its own cores.

**Layers too wide for the chip.** `support/wide_layers.py`: the declared cost-only decision `split_wide_layers`. A
shared kernel maps to one soft core per position; a core wider than the chip's cores is neuron-split inside one pass, so a
kernel that needs more cores than the chip holds is refused. Declared, the walk (`banks.kernel_parts`, read by
`mappers/conv_helpers.map_shared_weight_conv`) cuts such a kernel along its outputs into parts of at most `max_neurons`
columns, one bank each, as a linear layer's output tiles, and the planner places the parts of a position in as many
passes as they need, with a copy per position or on shared copies. `WideLayerSplit.holds` is the packer's verdict on the
core alone, at the most rows it may take (two per input under per-axon sign, one operand row per output where the chip
fuses adds); a kernel one pass holds is never cut, and a fan-in no pass holds stays refused by name. The parts keep the
perceptron, its readout range and the whole fan-in, so the outputs and the inputs each conversion sums are unchanged (the
lemma on neuron split and output tiling; the static check compares the parts with the unbounded IR neuron by neuron).
`WideLayerSplit.of(platform)` is read by every walk that holds the chip's declaration: Soft Core Mapping, the search's
candidate, the scaling ladder, the wizard and the snapshot panel. The key is walk-only (`mapping_structure.WALK_ONLY`):
`layout_kwargs` leaves it out, since the planner takes the walk's cores. Refused by name
(`plan_declarations.WideLayerSplitError`) without `allow_scheduling` and beside `layer_core_types`.

**Grouped convolutions on cores.** `mappers/grouped_conv.py`: under a packaging contract that holds
`grouped_convolutions` (`platform/packaging_contract.py`, declared by the function-bearing key
`grouped_convolutions_on_cores`, value domain only), a grouped or depthwise convolution becomes a convolution mapper whose
perceptron holds the compact kernel (the module's own weights, each output's own group). `grouped_banks` cuts the dense
kernel with zero blocks into tiles of as many consecutive groups as one core's rows and outputs hold (`group_tiles`), one
bank each, and a position's core reads its own groups' channels (`KernelTile.sources`). A group larger than a core keeps a
tile of its own, fused, neuron-split, or cut under `split_wide_layers`. Refused by name (`GroupedConvolutionError`): a
gauge per input channel, a fold per position, pruning masks, and a reader that folds one patch for every output. A padding
the patch gather cannot express stays the host op of its module, as every grouped convolution does undeclared.

**Position multiplexing (W02).** `support/position_multiplexing.py`: the declared cost-only decision
`position_multiplexing` composes a segment that holds a shared bank's instances as one copy per bank served in turn:
per dependency level, the level's owned cores take the validated capacity split, and its copy keys (bank, extent) of
one instance count run together while one instance of each packs on the declared cores; a run of n instances is n
passes of identical shape multisets, the first programs the copies (`run_heads`), every later one is resident.
`support/schedule/pass_planner.SegmentPassPlan.run_heads` carries it to both planes (`resident_flags`), to the builder
(`packing/hybrid_build_scheduled._flush_scheduled_subsegments`, with the bank-sharing flags of
`packing/schedule_bank_clustered.multiplexing_shares`) and to the shape-only answers (`plan_program_passes`,
`collect_noc_fragments`, `compute_mapping_stats`, `verify_hardware_config`, `build_layout_plan` take the keyword).
`packing/schedule_bank_clustered.mark_multiplexed_residency` verifies, per physical core, that a pass after its run's
first holds exactly the first pass's bank regions before marking it weight-resident. Refused by name
(`platform/mapping_structure.PositionMultiplexingError`): more passes than `max_schedule_passes`, a copy that packs on
no declared core, a declaration without `allow_scheduling` or with a `residency_plan`, and a segment whose bank
instances IR elimination compacted into owned cores. The decision is per segment: one that holds a dynamic operand
bank's instances takes the capacity split, as undeclared (an operand bank's payload is written anew for every input, so
no run of passes serves one copy of it), and every other segment shares its kernels. For the same reason a batch
pipeline is refused beside operand cores (`plan_declarations.refuse_slots_beside_operands`), and resident layer copies
where the operand cores are a pool of their own (`refuse_resident_copies_on_role_pools`).
On a chip that packs per axon (one weight sign per input row) every position places signed rows of its own, so no kernel
is shared: a declared `position_multiplexing` is refused by name there
(`plan_declarations.refuse_kernel_sharing_on_signed_rows`, called by both doors, the capability and the builder), never
planned with one copy per position. `ChipCapabilities.position_multiplexing` is declared-only.

**Work per pass.** A program with one stored copy of each kernel holds tens of thousands of passes, so what is asked pass
by pass reads that pass only. `noc/stages.execution_stage_depths` given the program's wiring hands the pass projection
the wires between the pass's own soft cores, and `packing/carried_slices.CarriedNodes` answers `carried_nodes` for every
stage from one sweep over the stages.

**The partition as data, and layers that stay.** `support/wavefront_groups.level_plan` decides where the wavefront
groups of a segment end: by the closing rule (one copy of the group's banks no longer packs, moved from
`support/pipelined_multiplexing.py`), or by the declared `wavefront_group_ends`, the program's levels, numbered from 0
segment by segment, after which a group ends. A declared `layer_copies` may name `stationary` layers, whose copies stay
on fixed cores over every group and every batch (`support/stationary_cores.py`). The planner reserves those cores per
segment and level before it plans, and every other group runs on the cores left. `support/segment_keys.py` resolves
the three program-level declarations (allotment, ends, stationary layers) to what each segment is planned with; the
shape-only plane (`plan_program_passes`) and the builder (`packing/scheduled_plan_inputs._resolved_keys`) both call it.
Each pass pins the cores of its stationary layers (`schedule_resident_cores`: `noc/wavefront_fragments.pinned_layers`,
`packing/pipelined_build._keep`, `packing/schedule_residency_plan.mark_fit_residency`), so the period census writes them
once, and `check_stationary_fit` holds every loading pass beside the pins on the declared pool. Refused by name: a
level the program does not have, a group whose banks do not pack together, a level without a shared bank inside a longer
group, an end inside a segment without a wavefront, ends beside `wavefront_group_cores`, a core that holds a stationary
layer beside another one, a stationary operand layer, and stationary layers above the chip or outside the wavefront in
passes that load more than once. Undeclared, every plan is the planner's byte for byte.

**Shared barriers.** A barrier stands between any two passes, unless `products_per_barrier` D is declared
(`support/barrier_intervals.py`). Then the passes of a segment form intervals: no pass of an interval reads a value that a
pass of it produces, only its first pass writes weights, and it holds at most D passes, so each core computes up to D
products between two barriers. In a wavefront group (`interval_wavefront`) an instance runs in the first interval after its
producers in which its bank's copies have a product left; the passes composed outside the wavefront, the turns of a batch
pipeline's inputs among them, join the interval before them where the rule allows (`pass_intervals`). The plan states each
pass's interval (`SegmentPassPlan.intervals`, `ProgramPassPlan.pass_intervals`, `LayoutNocFragments.pass_intervals`), the
builder writes it on the stage (`schedule_barrier_interval`), and one rule counts the barriers of a built program
(`stage_pass_census`, which the record and `LayoutPlan.from_hybrid_mapping` read) and of a plan. The order of an interval's
passes on different cores is open, so the carry census holds a value from the interval that produces it until the interval
that reads it last ends (`schedule/pass_carry._peak`); that peak meets the declared `carry_buffer_bytes`. The static check
rejects a read of the own interval (H9 `read_inside_interval`), a write inside an interval (H10 `write_inside_interval`)
and an interval that is no run of passes (H10 `barrier_order`). Undeclared, or 1, every plan is the planner's byte for
byte. The partition planners of `search/problems/partition` time one barrier per pass.

Where passes share barriers, the buffer also holds the values that cross wavefront groups (`support/group_carry.py`): in the
interval that makes one, until it has left the chip, and in every group that reads it, from its first to its last reading
interval. Such a value is loaded once for each group that reads it (`group_reloads`, one more boundary-in crossing beyond
the first).

**The order of a batch.** A run of the batch pipeline serves B inputs, and each run loads all weights again. With
`group_serves_batch` declared (`support/batch_order.py`), the runs of a batch take turns per load: every run executes the
stages of one load of weights, then the next load starts, so a load serves the whole batch whatever B a run overlaps. The
passes of a run do not change. The builder states on each stage the load it runs on (`schedule_batch_load`), `batch_order`
gives the order of a batch, and the write law spreads a load over the batch (`batch_rounds.inferences_per_period`). The
static check (`certification/program_check/check/batch_turns.py`) rejects a write inside a load (H10 `write_inside_load`), loads
out of order (H10 `load_order`) and a read of a value that the own group keeps in the buffer over the end of a load (H9
`read_across_runs`).

**Writes and transfers beside the computation.** With `write_bytes_beside_pass` W declared (`support/overlap`), a core may
take weights while other cores compute: up to W bytes beside each pass, into cores that compute nothing in the pass's
barrier interval. These are the cores that the present load leaves free or has used for the last time in the last run of the
batch, which take the next load, and the cores whose own first product comes in a later interval, which take the present
one. With `transfer_bytes_beside_pass` T declared, a value that crosses loads enters the buffer in the interval before the
first one that reads it and leaves it in the interval after the one that makes it, and it takes room in both
(`group_carry.spans_beside`, the census key `onchip_peak_beside_elements`). One write port and one store serve everything, so
w written and m moved bytes fit beside q passes where w / W + m / T <= q (`OverlapBudget.room`). `plan_overlap` plans the
batch by one rule on both planes: it fills the intervals in the order of the tiles' first products, and what is missing when
a tile's first interval comes is written before that interval, alone. A plan needs `group_serves_batch`, a
`products_per_barrier` of at least 2 and `inference_batch_K`, since the schedule states each run of the batch. The built
program states it (`schedule_overlap`: the budget, the intervals, the core of each tile, the writes, the transfers;
`deployment_record/build/program_census/overlap_schedule.state_overlap`), the record seals it, and the batch executor runs it
(`chip_simulation/value_run/batch_execution.run_batch`). The static check reads every rule off the program
(`certification/program_check/check/overlap.py`, `overlap_values.py`). Undeclared, every program and price is unchanged.

**Layers of one instance.** A layer whose weights serve one instance, as a classifier's, runs in passes of its own after
the group. With `unshared_layers_share_passes` declared, it is a copy key of its own (`pipelined_multiplexing.own_keys`) and
joins the wavefront groups by the same rules, so under a batch pipeline it runs as soon as its input is ready.

**Plane parity (W04).** `layout/`: `pack_layout` is the hard-core packer on shapes: it runs the one greedy engine with
fusion wired only under declared coalescing (`run_placement(allow_coalescing=)`, as `HardCoreMapping.map` does) and
keeps a wide spec whole, so a fused core is one used core of k x A axons on both planes. A spec carries what the engine
reads on a soft core (`LayoutSoftCoreSpec.weight_bank_id`, `LayoutSoftCoreSpec.coalescing_group_id`); a layout core
notes the banks it hosts (`note_resident_bank`) and its placed regions (`LayoutPackingResult.core_regions`). [U-CG] A
spec also carries its core's coalescing role (`LayoutSoftCoreSpec.coalescing_role`, set by the shape walk, `finalize`
and the adapter as the group is): a coalescing group stays in one pass wherever it packs alone, and a group whose
members each hold their whole fan-in (`schedule_budget.WHOLE_FAN_IN_ROLE`, the only role this tree's builders emit)
shares no partial sum, so where it alone exceeds one pass the capacity split plans it as its members, each one bundle
accumulated as an ungrouped spec is, never cut inside one (`schedule_budget.pass_atoms`); a group with any other member
keeps one pass and is refused by name where it does not pack. The static check's H9 reads the same rule
(`schedule_budget.splits_between_members`: `coalescing_group_cut` names a member, or such a group, run in two units).
`packing/infeasibility_proofs.CoreCapacityRefusal` (a `ToolchainRefusal` and `RuntimeError`, with `named_message` and
`refusal_name_of_message`) is the one capacity refusal of both planes: the greedy engine raises it where it had no core
left, `_validate_coalescing_budget` for a wide core no declared count can coalesce, the scheduled builder for a segment
the planner reports infeasible, and `collect_noc_fragments` for an unschedulable candidate (was `ValueError`);
`PlannedPassPackingRefusal` remains the guard for a planned pass the packer cannot place. The builder's pass planner
packs each IR core under the class the packer reads on its soft core (`packing/segment_specs._segment_specs`, moved
from `hybrid_build_pool` at the pack integration and re-exported there, beside `segment_specs_for`; `BASIS_PROVENANCE`);
[F2] it chooses the spec per core: the layout record where the core has one, the reconstruction from the IR core only
for a core inserted after the layout walk (a lane fusion's pool cores, a depth-balancing relay); a record predates the
rows a lane fusion adds, so a fused add's accumulator is planned at the axons the builder places (its record's extent
plus its operand rows) and states those rows (`LayoutSoftCoreSpec.operand_axons`), which `packing/residency_tiles`
counts as no programmed cell, as `CoreOccupancy` counts a built core (W08: the lane's port); the order facts the
capacity split reads (segment id, latency tag) have one source per segment, the records' where every core has one
and they order every fused add's operand, else every core's reconstruction. The greedy engine's core-state index (`greedy/used_index.UsedBuckets`) holds its states per (group, class), the group
being every core or one weight bank among the cores hosting it (`greedy/pack._best_used_core`). The bank-clustered
composition is adopted only when its later passes place regions inside pass 0's
(`support/schedule/bank_clustered_law.placement_regions_hold`), so the planner declines on both planes the
compositions the executed verification would refuse.

**Physical tiles (fix round).** A fused core states its members (`LayoutHardCoreInstance.component_axons`,
`LayoutCoreSnapshot.component_axons` and `.tiles`, as `HardCore.fused_component_axons` does on the runtime packer);
`LayoutPackingResult.cores_used` stays the count of allocated crossbars. `noc/pass_program.py` holds `PassProgram` and
`packed_pass_program` (moved from `noc/fragments.py`, which imports both): every `PassProgram` states per core the cells
of each physical tile it occupies (`core_tile_cells`, a fused core's used rows filling its members in order), the
closure's `core_sign_rows`, and the signed rows per tile (`core_tile_sign_rows`); `PassProgram.cores` counts allocated
crossbars and `PassProgram.tiles` physical cores, the count every priced quantity reads. `packing/residency_tiles.py` is
the physical-tile SSOT of both planes: `declared_tiles`, `core_type_tiles`, `tile_extents`, `tile_rows` (a core's used
rows over its tiles) and `expand_to_tiles`. `crossbar_utilization.py`: `CoreOccupancy.tiles` and
`CrossbarUtilizationReport.physical_cores` beside `cores_allocated` (allocated crossbars, the sealed field).

## Split fragments by reference and pass pools (P1)

From the P1 build (`11_wave2/sched_memory/scout.md`, `11_wave2/integration2/p1/conflicts.md`). No direct child of
`mapping/` is added, removed or renamed.

**Fragments by reference (R1).** `packing/softcore/fragments.make_real_fragments` gives each neuron-split fragment a
compaction descriptor over its parent's weight payload (`window_descriptor`): a stored float64 payload's rows and the
window of its columns, a descriptor parent's (a compaction, an earlier fragment) rows and the window of its columns, a
per-axon parent's logical rows (each payload row once, `sign_split.logical_starts`) and the window of its columns. A
split therefore stores index arrays and no weight array; the index arrays are shared within one placement
(`RuntimeMaterializer`'s memo, `sign_split.memoized_array`). `materialize_compacted` of the descriptor equals the copy
recipe's window (`parent_dense[:, lo:hi].copy()`, or a per-axon parent's logical window split again) in bytes, dtype,
shape and C-contiguity, so every placement resolves the grid it resolved before. A window it would not equal keeps the
copy: a stored payload of another dtype (the recipe casts to float64), and a per-axon window whose all-zero row holds a
negative zero (`keeps_a_signed_zero`: the logical view writes every zero as +0, `materialize_signed` keeps an all-zero
row as it is). A fragment's grid is read through `get_core_matrix`. Named changes, none priced: an exact-fit fragment
placement is no longer plain, so its resolved grid is a fresh grid of the content-keyed memo instead of the fragment's
own copy (equal windows of one payload share one grid), and a pickled program stores each payload once.

**A placed mapping keeps the cores it uses (R2a).** `packing/softcore/hard_core_mapping.HardCoreMapping.map` drops its
reference to the pool it drew from once placement is done (`unused_cores` is empty afterwards). The pool is the
caller's: placement takes its cores from the caller's list in place, so an unscheduled build's next stage draws what is
left, in order; a scheduled pass's fresh pool (`hybrid_segment._flush_scheduled_segment`) and a fused stage's private
level pool (`retimed_levels.attach_retimed_level_stages`) are freed with the call that made them. `unused_cores` stays
an attribute (the program forms' `core_mapping` row); nothing reads it after placement.

## Host-kernel replay hook (Wave 2 final unit ux, W49)

`ir/types.py` holds `HOST_KERNEL_REPLAY`, a context variable that is None by default: while
`certification.host_condition.host_kernel_replay()` arms it, `ComputeOp.execute_on_gathered` (the deployment seam the
one host evaluator, `chip_simulation/hybrid_run/host_compute.execute_compute_op_torch`, calls for every executor)
hands each call's op, a copy of the kernel input taken before the kernel runs, a copy of the result and the kernel
(`_exec_module`) to the replay, which re-runs that kernel on copies in the same context per sample and on the batch to
check Theorem 1's host condition (a module that writes its input in place leaves the deployment's output the unarmed
one). Unarmed, the seam's outputs and cost are unchanged.

## Per-sample host-kernel evaluation (Wave 2 final unit ups, U-PS)

`support/host_kernel_evaluation.py` is the declared host-kernel evaluation of a deployed program
(`host_kernel_evaluation`, `config_schema/registry/entries_host.py`). `declare_host_kernel_evaluation(ir_graph, mode)`
stamps `per_sample` on every host op's `params` (Soft Core Mapping calls it at the end of `_derive_ir`); `batched` or the
key absent stamps nothing, so every program is the base's byte for byte. Every evaluation of a `ComputeOp`
(`execute`, `execute_on_gathered`, `probe_on_gathered`) goes through `ComputeOp._evaluate`, which reads the stamp
through `evaluate_host_kernel`: under `per_sample` the kernel runs on every sample alone (its own copy), the results
concatenated in order, so a sample's host values are a function of that sample alone and Theorem 1's host condition
holds by construction for fp32 host convolutions and matmuls, which are batch-dependent on their batch. The stamp rides
on the program (its pickle included), so every executor follows it alike; the armed replay receives the declared kernel.
A kernel that cannot run on one sample alone, or that gives other than one row for one sample, is refused by name
(`PerSampleHostKernelRefusal`). `twin_as_program(program, capture, model, samples)` evaluates an NF twin's capture as
the program evaluates its host kernels (one sample at a time where the program declares `per_sample`), the form every
parity gate reads the NF twin in.

## Infeasible declarations refused by name (Wave 2 final unit ux, W12)

Lemma A (admission): every program the toolchain admits meets the program and executor conditions, or the toolchain
refuses it by name (a `ToolchainRefusal`). The integrated screen's residue, every one a `WideFanInUnsupportedError`
(a layer's fan-in beyond one core on a chip that cannot coalesce, `platform/mapping_structure.py`), and the hypothesis
table's other guard sites are refusals by name, each keeping its builtin base: `WideFanInUnsupportedError(ToolchainRefusal,
ValueError)`, `CoreResidencyViolation(ToolchainRefusal, AssertionError)` (co-resident singletons that disagree,
`platform/core_residency.adopt_or_check`, H1-theta's guard) and `CyclicCoreGraphError(ToolchainRefusal, RuntimeError)`
(`latency/chip.ChipLatency`'s cyclic core graph). The packer's wrapper (`packing/hybrid_segment.reraise_packing_failure`)
keeps the name of any refusal raised inside `HardCoreMapping.map` under its own class (it kept `CoreCapacityRefusal`
only); an anonymous failure stays a `RuntimeError`, a crash, never a refusal.

## Dependencies
- `code_generation` — `cpp_chip_model` chip types (`SpikeSource`, chip model) for export, softcore packing, and spike-source spans.
- `models` — `Perceptron` and nn layers consumed by mappers; builders registry for the wizard layout verify.
- `transformations` — `PerceptronTransformer` weight/bias extraction; weight quantization and quantization bounds/verify for export; `pruning.committed_masks.commit_layer_pruning` in the conv mappers' forward (F.conv bypasses layer hooks).
- `torch_mapping` — `convert_torch_model` and encoding-layer marking in the wizard layout verify; `encoder_deploys_as_staircase_hop` in the placement-aware sync entry half-step fold (`support/bias_compensation.py`); `probe_witness_conversion`, `trace_and_convert`, the probe's `guarded` seam and the `BatchNormAffine` payload type in the requirement census (`capability/`).
- `pipelining` — `ModelRegistry` model loading in the wizard layout verify.
- `chip_simulation` — spiking-semantics constants for pruning liveness.
- `tuning` — activation-shift calculation for bias compensation.
- `common` — env flags (`cuda_debug_enabled`), `best_effort` wrapper and `refusal.ToolchainRefusal` (`support/compute_modules.py`: `HostOpWriteError`, `HostOpAliasError` (review round 16: a host op guarded as a copy met another layout or returned a view); `support/shape_probe.py`: a host op whose value is not a tensor, a run-time shape value, has no IR form and is refused by name as `NonTensorHostValueError`, still a `TypeError`; a host op whose value does not carry the batch on axis 0 alone, `ComputeOpMapper.batch_layout_violation`, has no value-program buffer form: `HostValueBatchLayoutError`, a `ValueError`; both name the operator, `ComputeOpMapper.host_operator`, and the FX node).

## Dependents
- `chip_simulation` — runs simulations from mapped `HardCoreMapping`s / segments.
- `code_generation` — generates chip code from mapping outputs.
- `config_schema` — mapping-related configuration surfaces.
- `gui` — visual inspection of mappings.
- `models` — model-side hooks into mapping types.
- `pipelining` — pipeline steps that drive mapping, packing, and verification.
- `search` — architecture search over shape-only layout estimates.
- `spiking` — spiking-node interplay with IR types.
- `torch_mapping` — builds the mapper graph that this module consumes.
- `transformations` — transformations parameterized by mapping structures; `channel_scale_equalization` discovers migratable pairs via `channel_axis_walk` over the `ModelRepresentation` graph accessors.
- `tuning` — tuning stages that consult mapping/latency info; `lif_affine_fold` discovers fold consumers via `channel_axis_walk`.
- `visualization` — plots of IR graphs and core layouts.

## Exported API
`__init__.py` re-exports the public mapping surface:
- IR types: `IRSource`, `IRNode`, `NeuralCore`, `ComputeOp`, `IRGraph`, `WeightBank`.
- Mapping: `IRMapping` (model → IR).
- Platform: `ChipCapabilities`, `MappingStrategy`, `compute_core_input_count`, `compute_fc_tiling_mode`.
- Packing: `SoftCore`, `HardCore`, `HardCoreMapping`, `greedy_pack_softcores`; hybrid — `SegmentIOSlice`, `HybridStage`, `HybridHardCoreMapping`, `build_hybrid_hard_core_mapping`.
- Latency: `ChipLatency`, `IRLatency`.
- Scales: `compute_per_source_scales`.
- Pruning: `prune_ir_graph`, `compute_propagated_pruned_rows_cols`, `GlobalPruningResult`, `compute_global_pruned_sets`, `compute_model_io_boundary_policy`.

## Host-chip boundary census (U-J)

`support/host_boundary.py`: what crosses between the host and the chip per inference beside the pass carry, counted
on a finished shape-only walk by the carry census's rule (a producer's whole published slice, once per direction):
the network input read on chip, each host operator's output read on chip, each on-chip slice a host operator or the
network output reads; one transfer per direction at each such boundary; and the elements the MAC-free host operators
read and write (`module_macs` counts none), at the host executor's float32. The walk records each host operator's
sizes as it walks (`layout/layout_ir_mapping.LayoutIRMapping._host_io`); a walk without its wire census states none.
The deployment record's edge host prices it (`deployment_record/cost/host_terms.py`).

## The fragments' schedule census and the capacity refusal's binding unit (U-PP)

`noc/fragments.py`: `LayoutNocFragments.schedule_census` is the `(pass_count, sync_count)` of the program its passes
are, by the sealed record's rule (`deployment_record/build/from_mapping._pass_census`): the planner's passes per
segment and their syncs where the program is the planner's (`ProgramPassPlan.total_pass_count`, `sync_count`), and
(0, 0) for the single pool (no scheduling, or the fit rule), whose stages carry no pass index. The candidate view
reads its pass and sync counts from it (through the programming census), never from layout statistics a caller packed
on other segments: on a projection shortcut's residual block the statistics packed without the walk's runs plan the
depth segments (SD-13: 18 against 21 passes and stages on ResNet-18 at the PIMCOMP geometry). The plane-parity gate
(`tests/unit/mapping/plane_parity`) compares the candidate's census with the sealed schedule record's at every point.

`verification/capacity/estimate.py`: the scheduled estimate carries its binding quantity, the largest unit that must
be co-resident (`largest_atomic_unit`, one softcore's fused bundle, which no phase splits) and its segment
(`atomic_unit_segment`), beside the phase count; `cores_needed` stays the single-pool sum on both paths. A scheduled
refusal (`CapacityExceededError`) prints the unit ("the largest unit that must be co-resident needs N cores (segment
S); D are declared"), carries it as `cores_needed`, and states the sum only as the labelled field `single_pool_sum`
(SD-14: the 48-core refusal printed 115,940 cores where 192 cores placed the IR; the binding unit is 148). The
unscheduled refusal keeps the sum as its bound, its text unchanged.

**[U-IN] The raw input at the boundary gauge; survival by the program's kept-column rule.**
`support/input_root_gauge.py`: a core that reads the raw input (the encoding layer placed on chip) folds the input root's
boundary-table gauge, the run's input data scale, in the source walk (`fold_input_root_gauge`, called by
`compute_per_source_scales` under the wire currency, each layout node between the root and the core applying its own
`propagate_source_scale`); the wire-gauge seam passes the gauge (`establish_wire_gauge`) and the graph keeps it only
where a core folds it (`input_wire_gauge`), the IR carries it where a core reads the raw input (`stamp_ir_input_gauge`
from `IRMappingCore.map`), and `support/activation_scales.py` gives the raw input (`RAW_INPUT`, -2) that fold gauge over
its unit buffer gauge, so the divisor table every executor reads divides the raw slice by it. A host op reads the raw
buffer at one; a value-domain or TTFS program never folds it. `pruning/deployed_neuron_survival.py`: each core's deployed
outputs are derived by the program's own rule (`core_deployed_channels`: IR pruning's `pre_pruning_col_mask` composed
with `packing/softcore/compaction.compaction_keep_indices` over the core's current masks, where a bank-backed core keeps
its pruned channels until Soft Core Mapping), keyed by (column, channel), and a record projects through its perceptron's
declared `output_channel_axis` (`record_layouts`); an underivable core or record refuses by name (`SurvivalRefusal`).

[U-RSHIFT] `support/received_field.py` and `support/received_shift.py`, the received shift: a reader's correction for a
shift its inputs receive (Soft Core Mapping's `_negative_shift`, the gauge seam's lift) is its own linear response to the
field each axon receives. `received_shifts` carries each source's field through each node's own forward, on one zero
sample's shapes in float64 (a padding slot, the unshifted part of a join and a pool's border window receive none or their
share; a maximum passes a field constant on its windows, a LayerNorm absorbs one constant over its group; any other kind,
an operand product, or a shifted op whose input already carries a field refuses by name, `ReceivedShiftRefusal`).
`correct_for_received_shift` is the one writer, in three forms decided by exact equality of the field rows: today's
arithmetic and bytes where every axon receives the source's own value, one bias where every position reads one row, else
a bias per position through the fold unit's position form. Sources compose: a reader records the sources it compensates
and the sum of their fields, and a call whose source it already compensates writes nothing. `bake_received_shift` is
what the policy (`negative_shift.apply_negative_value_shifts`, every shift of one call at once), the seam's lift and the
opt-in install call, and its census line prints only where a reader's field differs from today's bake;
`compensate_projected_weights` re-derives the correction at a weight projection. `mappers/scale_propagation.py`'s one
stamp writer keeps a stamp row per position for a perceptron whose positions hold their own bias
(`transformations/perceptron/position_bias.held_per_position`); `mappers/operand/gather_chain.mapper_output_shapes`
places its zero sample on the model's device.
