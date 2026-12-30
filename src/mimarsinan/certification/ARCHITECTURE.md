# certification

Deployment-faithfulness certificates. The certification observable is the
per-neuron, per-window SPIKE COUNT (an integer): post-WQ chip arithmetic is
integer weights x integer counts, so count equality across backends is exact
by construction under the integer-exact accumulation contract, and
accuracy(oracle) + counts(oracle == backend) derives accuracy(backend)
[spiking_deployment_calculus §17].

## Key files

| File | Role |
| --- | --- |
| `spike_certificate.py` | `certify_spike_counts` + `SpikeCountCertificate`: typed reference↔backend count comparison; per-backend exactness classes (`exact` / `counts-export`), fail-loud on unclassified backends. |
| `value_certificate.py` | `certify_twin_flow_values` + `ValueWindowCertificate` [mvm]: node-granular fp64 value-window twin edge (identity ↔ packed value programs) with the measured `VALUE_TWIN_FP64_ATOL`; no vacuous pass. `exposed_nodes(hybrid_mapping)` [WI-5e]: the nodes a packed program's stages write (segment outputs and pass carries); the value twin gate builds its identity reference exposing them (`fp64_identity_program(ir, exposed=)`, `build_identity_hybrid_mapping(exposed=)`), so a scheduled lane program, one segment, has its carries compared instead of refused as backend-only; a program whose backend writes no node the identity keeps inside is unchanged. |
| `operand_certificate.py` | [N2] `certify_payload_cells` (the payload edge: every cell the executor programs into an operand core against the golden's codes, per sample, and within its bank's `payload_bits`; a payload cached across samples fails, so does a code beyond the width) and `certify_operand_program` (R, C on common nodes, C on carried nodes against the golden, golden on both programs, host ops bitwise, the golden on the first samples alone against the batch, the payload edge, and the nonzero census of payload codes, operand-core outputs, host-op outputs by op kind and outputs; every edge counts a mismatch by equality, so a NaN is one; a program without dynamic operand banks refuses by name, `OperandCertificateError`). |
| `host_condition.py` | [W49] Theorem 1's host condition checked by the sampled run: `host_kernel_replay()` (every host-kernel call of the deployment seam replayed, on copies of its input as it came in, on each sampled input alone and on the repeated batch, at atol 0), `HostConditionCertificate` (each batch-dependent, nondeterministic or several-placement kernel named; `established`, `outside_scope` by name or `not_checked`, batch invariance included where a kernel only ran on a batch of one; the deployment record's `host_condition` row), `host_condition_of(run, samples)` for any deployed program's flow (section below). |
| `count_alignment.py` | `PerceptronCountAssembler` (backend stage counts → perceptron channel vectors via IR provenance: `perceptron_index`/`perceptron_output_column`/`perceptron_output_slice`; placement = column × channels + slice), `certify_twin_flow_counts` (the FATAL edge: identity-IR twin ↔ packed program; returns `(cert, report, backend_node_counts)` so gate callers can reduce the backend's `{node_id: (B, n)}` counts — boundary traffic — without a second simulation), `certify_flow_counts`/`nf_perceptron_counts` (the model↔grid WQ-residual measurement, atol-governed elsewhere), `flow_perceptron_counts`, `intersect_aligned`. |
| `repair/` | The repair checker of a model-rewrite candidate (`worker`, run in its own process): the trusted reference built before any candidate code runs and fingerprinted (`reference`), the edit lint (`lint`), the target's builder (`targets`), and gates in words (`words`): the rewrite runs, library integrity, the trace, equality with the ORIGINAL model at two weight draws within the conversion test's bound, the conversion test unchanged, the converted program against the original's outputs, the host MAC share cap, and the chip's mapping verdict of the deployability mode (`chip_gate`, not implemented: a run, an episode or a check that names a chip is refused by name with `ChipGateNotImplementedError` before any model call or candidate code). Driven by `search/optimizers/compilagent/repair`. |
| `twin_schedule.py` | `twin_schedule_diagnostic`: per-node (stage, core-latency) table comparison printed on twin-cert FAILURE — triage aid, not a predicate (packed programs can preserve effective schedules while latency tables differ). |
| `record_certificates.py` | `certify_run_records`: typed Edge-B certificate over two backend `RunRecord`s (per-core in/out + segment output counts); used by the SANA-FE and Loihi steps after their first-diff asserts. |
| `program_check/` | [W15] The static per-deployment check of Theorem 1 and Proposition 2 (`check_deployment`): input-independent and read-only, it reads a built program against the identity program of the same IR at the declared geometry as every executor's stage loop reads them (`view`: per executed unit the used core rectangles with the weights the HCM uploads, the bank block on the bank fast path, each used column's IR neuron by its placement record, each used axon row's source as one code both programs share) and reports one status per row of `CONDITION_MAP`, each failure under one of the condition's named `RULES` (every rule has a seeded mutant or an `UNMUTATED` reason, `tests/unit/certification/program_check`) (`check`): `tiles` (every neuron's executed fan-in summed per source, its bias and the I/O wiring equal the identity's, the placements a bijection onto its neurons, host stages its host ops and fixed functions), H1-theta, the stamped laws and H6 in the same sweep (`tiles`); the bank blocks against the grids, every memo and span cache against its derivation, each unit's slice deliveries by the stage loop's own `executed_reads.slice_deliveries`, and the host ops' training mode (`reads`); H1-latency, R1, R2 (every delay the stage loop applies) and R3, and R4's per-slice kinds and, under a phase-dithered encode, each encoded slice's channels as the program's table gives them (`phase_channels.channels_of`, the encoder's own read) against the channel identity of the IR neuron at each program output (`unbounded.keys.output_channels`, read off the IR, never off a builder's table) (`timing`); H0 and R5 with the level flag the executors read (a re-timed level unit only where layers hand on whole counts: owed under fire while integrating, admitted under integrate then emit; `check/placed_pass`: the views and the run on source names read such a pass's level units, so its own placed cores, which the chip loads, are held to the identity program a second time), H5-collapse per carried wire, H8 (integer lattice, each executor's upload dtype and exact integer reach, the synchronized TTFS lattice numerator 2S) and H9, R6 (`executor`); H7 on a per-event core (`unit_forms/per_event`: no co-residency, fused fan-in or level unit, a fan-in fragment named by its partial-sum role or coalescing group, and every placed neuron folds its identity neuron's own events, source and weight, in slot order, so an output tile of a neuron split passes by its record and never by its split label); H10 (resident passes against their programming pass, unit by unit: under per-hop retiming a resident pass's level unit against the programming pass's level unit of the same ordinal, fix round of integration pass 2, exactness review F1; the barrier intervals a program states, `barrier_interval`: only the first pass of an interval writes, and H9 names a read of a node of the own interval; `check/batch_turns.py`: the loads that each serve the whole batch, `batch_load`: only the first stage of a load writes, and no stage reads a value of its own group over the end of a load; `check/overlap.py` and `check/overlap_values.py`: the writes and transfers beside the computation, `schedule_overlap`, read on the intervals of the batch: each tile written whole on a core of its own, after every write of that core's earlier tiles and every product with them and before the interval of its own first product, each value that crosses loads out of the buffer once after it is made and in it once, after that, before the interval that reads it, and the bytes beside an interval and in the buffer as the estimate assumes them; pinned cores against the declared pool, pins without a pool named, `residency`); Proposition 2's H8-staircase, the static parts of H2, H3, the seam currencies (unit gauges on every channel: a per-channel entry currency or host gauge is never read by its mean, the exact unit's verify minor V2, CL9 of integration pass 2) and the half-step fold, H4 (not static) and the identity program as the IR's network (`network`). `declaration` is what it reads of a run (`declaration_from_config`); `forms/` is the registry of program forms, attribute by attribute with the predicates that read each (`base`) and the registration of a unit's forms with a predicate or an unread reason (`registry`; an element of an unregistered class, kind or attribute, or a registered form no predicate reads, fails by name); `report` reads Theorem 1 and Proposition 2 apart, names in each verdict the executor code clauses and reference assumptions it rests on (`ASSUMED`: `established on the program; assumed: ...`), and gives the two certificate records the deployment record carries beside the sampled run's. [E1 F1] `unbounded/` is the `ir-tiling` condition (kind `reference`, both theorems): given the same network's IR at unbounded geometry (`check_deployment(unbounded_ir=...)`), `reference` first holds it to an untiled IR (every neural node keyed, its perceptron's whole output for its column, one node per perceptron and column, no coalescing or partial-sum group, every neuron and host-op name once: `reference_geometry`); `keys` names every IR neuron by its identity there (perceptron, output column and channel; a host op's name and output index; the raw input's index) in one code space for both IRs, every node read through the compaction the identity builder applies (kept rows and columns only, a dropped column's readers off); and `predicate` holds the deployment's IR to it neuron by neuron: every neuron once with its whole fan-in summed per source identity, its bias, threshold, scales and the boundary maps, grid and activation kinds, the readout law as the function it declares (`laws`: [U-CR C-1] laws that differ only in clamps, the ADC's levels and the output clamp's lo and hi, are the same function on each column where both laws' clamps contain the column's reachable bound, the ADC's `rnd_t(acc_bound)` and the output's `rnd_s` of the |z| bound; an identity ADC stored at another width than its unbounded node's, or an identity output law clamped at another core-wide bound, is the same function, a clamp that binds or an operand column is not; a fused operand compares by the neuron its row reads, `KeyedIR.law_row_codes`, since the row's index moves with the tiling and its zero weights show no source), under timed semantics the latency and stage each IR's identity program runs it at (`latency`: the core graph's ALAP latencies, `core_graph.alap_latencies`, the derivation held on every check to the identity program the check builds, `IdentityFacts`; timed is the declaration's, and identity facts with no latency under a timed declaration fail `timing_derivation` by name), every host op the same function of the same neurons, the same program outputs, and under a dithered encode the channel table each identity program carries keyed on the neurons' channels; where it holds the verdict reads against the IR at unbounded geometry, drops the `IR tiling` assumption and assumes the `neuron-keyed identity builder` until `identity-ir` holds, and without the IR at unbounded geometry its status is `assumed` (never counted as held in `exact_match_fraction`). Under a dithered encode every verdict assumes the `dithered encode` executor clause. The condition map with every rule and mutant is `RA/11_wave2/exact/w15_condition_map.md`, with E1's rows in `RA/11_wave2/e1/condition_map_e1.md`. [E6] Every program form the integrated units build is registered (the census of the integrated head; `forms.base` names each attribute's reader; an IR weight bank is an element of its own, `ir_bank`, and an element without an instance dict is read by its slots and class), and `unit_forms/` holds their predicates: N2's operand banks (`operands`: per core the value executor's operand blocks, cleared from the static weights every condition reads, and their terms of H8 at the payload's width, read as live rows; `payloads`: every neuron on a bound bank reads the identity neuron's payload cells, `payload_cells`, under the IR's binding table, `operand_binding`, and no operand block sits on a fused core, `operand_on_fused_core`; H9 reads each stage's payload writes, `payload_unproduced`; the verdict assumes the `operand payload` executor clause), the lanes' fused operands by the source each operand row reads (`lanes`, rule `operand_source` of `laws`) with H8's bias clause only where an executor accumulates the bias (a law core's bias is its law's), N7's dropped rows (`pruned_rows`, rule `dropped_offset_row` of `N-identity`: every row pruning drops reads integer 0, value 0 a whole-step code k, M0 k = M_o by the law's own offset multiplier, the ADC passing the dropped term unchanged) and WI-5g's typed cell widths (`widths`, rule `cell_width` of H8); `residency` counts a wholly resident pass on its programming pass's cores (W03's fit pins) and names a core no declared type decomposes (`undeclared_core`); `unbounded/unit_keys` keys a lane core by its pool and pool output and a relay by the neuron it relays, and `unbounded/payload_cells` compares a bound bank's neuron by its payload cells, so `ir-tiling` reads lane, relay and operand programs. E6's rows of the condition map are in E6's step record (`RA/11_wave2/integration2/e6/logs/progress.md`, `RA/11_wave2/integration2/e6/w15/summary.md`). [U-LIF2 W15] `unit_forms/window_sum` is not a condition of the read-only check but a refusal at generation: the membrane program check of integrate then emit, which Hard Core Mapping runs before any simulation (`require_window_sum_held`). At a point that integrates then emits on a declared register, every core's window sums (per neuron, v0 theta plus T times the sums of its negative, and of its positive, weights and bias, over the weights the executor reads) must lie inside the register, strictly inside the rails of a register that asserts them, or the program is refused by name; firing while integrating and an unbounded membrane are not judged.. `unit_forms/conversions.py` (H6, `split_conversion`): a fan-in split over physical cores with a converter narrower than its sum, where each core rounds its own part; `require_whole_conversions` refuses such a built plan by name at Hard Core Mapping. The cost estimate does not read it |
| `randomized/` | X3a randomized deployments (plan Wave 1 section 10, theorem box): `instance` (canonical JSON integer networks), `generator` (seeded, declared space, named motifs), `cost_draws` (the registry's cost-only set partitioned; program-changing fields drawn one by one, G5's `residency_plan` among them from CL1, field by field and set only where the registry's relevance holds), `program` (mapper graph, integer IR at a declared geometry, IR relabelling; from CL1 the value programs carry G2's integer readout law, solved by `mapping.export.law_solver` on a grid of step 1, and `golden_relation` compares a run with the int64 golden at atol 0), `executors` (HCM, TTFS contract, value and nevresim runs captured per neuron and window; the midpoint input rate, so the identity encoder emits each declared count, and `encoder_counts` to observe it), `network` (the integer network N of an instance document, and what Proposition 2 claims of it per semantics), `arms` (the hypothesis-on strata, each on its own generator stream, among them a long-window stratum beyond the declared window range and CL-SG's two sign-split strata (every core type per_axon, unscheduled and scheduled draws; `cost_draws.DrawSpace.sign_split_rate`, 0 elsewhere, drawn last so no other seed moves), one hypothesis-off arm per exercisable hypothesis, one field each (from CL1 H5-skew and R6 switch G5's pass timing and the dependency-ordered walks off; the H1-latency arm, refused by name at the pass projection, and the windowed H5-collapse arm, inert under level units, are retired with their reasons), and, since E1 met R4, the R4 arm: the phase-dithered encode declared on both programs, the rotation's key switched from each channel's channel at unbounded geometry to its stage-input position, with a paired control), `runner` (one instance: its identity reference and one drawn deployment), `network/relation` (per neuron at atol 0: the deployment against the identity program, and the identity program against N), `attribution` (root cause by ablation: a channel-free rotation under a dithered encode, dependency-ordered walks under timing-free executors and integer counts under the synchronized LIF count executor, alone and together, then relabelling, geometry, packing, cut), `batch_arm` (the batch pipeline's arm, every output bit against the identity program run on each input alone; each verdict states whether the exactness theorem covers its semantics, and analytical TTFS, outside it by name, that differs by float rounding alone is `outside_scope`, never a counterexample; `run_instance(arm=ON_PARTITION)` makes the same comparison with the partition stated as data, drawn from the built IR by `arms/partition`: the group ends, each layer's copies and the layers that stay on the chip), `screen` (Clopper-Pearson bounds, teeth, the toolchain-as-shipped, harness-setting and long-window lines, the network relation, the int64 golden relation of the value runs, coverage with weights, input dependence and the fixed axes, and the denominators over every row of the hypothesis table it is given). Driven by `scripts/random_deployments.py`; the hypothesis table is `tests/fixtures/theorem_box/hypothesis_table.json`. [closure fix round, MN8] a run whose identity program and deployment agree but depart from the int64 golden is a counterexample of its line (`runner.run_instance`), attributed `golden_departure`; [closure fix round, X1] `Arm.encoding_placement` places the identity encoder on the host or on chip (`program.mapper_graph`), and the stratum `on_ttfs_offload` draws synchronized and cascaded TTFS with the encoder on chip (the first segment reads the raw input) at T in 3-12, half per-axon |

## Position multiplexing in the X3a partition and its certificates (Wave 2 pack)

From the pack unit (fragment `11_wave2/pack/arch_fragments/certification.md`, restated on the integrated tree).
`randomized/cost_draws.py`: the X3a partition has five parts; `residency_plan` is drawn by its fields (the closure's
CL1, `DRAWN_BY_FIELDS`), and `position_multiplexing` is deferred by name (`DEFERRED`, with `DEFERRED_REASONS` naming
why, which `randomized/screen.py` `coverage` prints): the screen does not draw it on this tree (a later CL1 round
draws it, the pack unit's follow-up P5), and its atol-0 evidence is the unit suite
(`tests/unit/mapping/position_multiplexing/`): the four TTFS variants with their one legal input encoding and firing,
and a direct residency certificate that checks every resident hard core against its run head's (matrix, bias,
threshold, latency and readout law) on value and LIF vehicles.

## The strict result of the static check (rework, package A)

`report.StaticCheckReport.verified_for_every_input(theorem)` is the one result that calls a deployment exact: every
condition of the theorem holds (none `assumed`, `not_static` or `failed`), and no clause of `report.assumptions.ASSUMED`
stays assumed. It is a certificate record's `passed`; `established(theorem)` keeps the reading of the program's own
conditions, whose verdict names what is still assumed. `open_reasons` lists what keeps a deployment from the strict
result, and `report.assumptions.TRUSTED` (the integer semantics, the numerical library, the host library, the check's own
code) is written into every record and report. Without the untiled IR, without an executor, or with a host op evaluated on
the batch, the result is not strict.

| Condition | Established by | Discharges |
| --- | --- | --- |
| ir-tiling | `unbounded/predicate` against Soft Core Mapping's untiled IR; `unbounded/unobserved`: a neuron from which no path of reads leads to an observed value (a network output, a host op's input, an operand payload, a source of an unkeyed node) in either IR may stand in one of them only (a coalescing group keeps its columns, soft-core compaction drops the others); the reads are followed upstream from the observed values, neuron by neuron, through nonzero weights; every such neuron is named in the counts and the certificate, their number and the first in the condition's note and the summary; any other neuron one IR lacks fails as `missing_neuron` or `extra_neuron` | IR tiling |
| identity-ir | `unbounded/identity_ir`: the single-pass plan against the IR it is built from, core by core (fan-in, bias, threshold, grid, law, operand cells, stage, start step), its host ops, outputs and boundary maps | identity builder, neuron-keyed identity builder |
| source-names | `source_run/`: the deployment's own executor runs the deployment and the single-pass plan once on source names, and every read is compared with the program | H0 dispatch, R6 walk, stage-input local time, producer-local carry, per-core output windows, dithered encode, operand payload |
| value-flow | `value_flow/recorder` on a run with the executor's own kernels | value-free control flow |
| kernels | `kernels/neuron_update` and `kernels/integer_law` at every step of each kernel's output, and under a declared leak at every bend of its map (`kernels/membrane_leak`); on per-event cores `kernels/event_update` | H8 operand, H8-staircase kernel, kernel separability, membrane leak |
| solved-laws, seam-currency (Proposition 2) | `network`: every stamped law solved again from what the solver was given at Soft Core Mapping (`law_rules.LawInputs`, kept in the untiled reference's cache entry); every core that reads a host op trained at the gauge the op emits, a scale-owning host op by its own module | solved laws |
| host-per-sample, payload-width | `unit_forms/host_ops`, read off the program | host batch independence, operand payload width |

`check/evidence.check_executor` fills the three executor conditions; `source_run.DeployedExecutor(flow)` is the executor
given (`static_program_gate.deployed_executor`: the run's own). They cover the value executor, the per-cycle LIF executor
(streamed, windowed) and the gated executor of integrate then emit, with the count or the membrane decode of the final
read; every other semantics stays `assumed` with the reason.

- **Names** (`source_run/names`): each neuron `(node, index)` has a number, carried in digits so that a name is exact in
  the narrowest format the executor casts it to (float32 at a spiking host gather and at the final read). A batch row holds
  one digit and its own row number, two images per input slot, so a mix of images or slots shows. A train adds to a name a
  fraction per step that sums to zero, so a decoded count is the name again.
- **What is compared**: names pass the executor's own store, assemble, encode seam, carry and gather;
  `chip_simulation/names_seam` puts a stand-in after the gather in the branch that a deployment runs. Every program's names
  are compared with that program's static reading (`source_run/reading`), never the two runs with each other. The kernel's
  weights, bias, threshold, law, grids, starting membrane and settings are compared with the program, and the per-cycle
  charge with the weighted sum of the received names plus the bias. Under integrate then emit each row must receive each
  step of one train of its source once over its window, in any order.
- **The recorder** (`value_flow/recorder`): a value is a tensor whose storage an operation wrote from a value. Outside
  `value_flow/sites.KERNEL_SITES` only copies may touch one, none may index a copy, and none may become a Python number or a
  shape but at `NUMBER_SITES`, which refuse the run or print. The Python code of an executor can read a value only through
  such a conversion, so every input takes the path of the names run.
- **One executor at a time**: a program's two runs (names, then values) follow each other on one executor, which is
  dropped before the next program's, and the recorder drops the references of freed storages. The carried slices of every
  stage come from one sweep (`ProgramView.carried`), so the check's time grows with the reads, not with the square of the
  pass count.
- **Read-only**: the runs execute `source_run/copies.executed_copy`, whose memos and latencies never reach the artifact.

- **Per-event cores**: the fold (`models/spiking/serial/fold`) is a fixed sequence of operations
  (`serial/event_update.EventUpdate`): `visits`, one `axon` per row in rank order, `bias`, `end`. In the run on names the
  deployment's own policy and fold run, and `source_run/event_step` stands in for the operations: the r-th one is given
  row r's events of this step and image, its weights and its number of visits, the bias comes after the last row, the
  step ends once, and each operation finds the membranes its neurons left (`event_sequence`). `axon` turns one value into a
  number, its visits (`sites.REPEAT_SITES`). `kernels/event_range` bounds it by the plan; for every number up to the bound
  `kernels/event_blocks` records the operation (`kernels/operations`): as many copies of one elementwise block, differing
  only in the visit that the events are compared with (`event_visits`). `kernels/event_update` runs the block on both sides
  of every step (`event_update`), and a step without an event and a visit without an own event at every membrane below the
  threshold (`absent_event`). Past `MOST_VISITS`, or on an operation that is not known to be elementwise, the kernel stays open.

A new operation on a value in an executor, or a new kernel, is declared in `value_flow/sites`; a new executor asks
`armed_names_run()` after its gather. Seeded faults, at least one per rule: `test_source_names`, `test_value_flow`,
`test_enumerated_kernels`, `test_per_event_executor`, `test_identity_ir`, `test_strict_verdict` in `tests/unit/certification/program_check`.

## Violated and open conditions, and the rejection

A finding of the static check is of one of two kinds, kept apart in the report, in its JSON and in the certificate
records.

- **Violated** (`ConditionResult.violations`, status `failed`): the program, the single-pass plan or an executor departs
  from what the condition demands at a named place. `report/rejection.theorem1_refusal` turns a violated condition of
  Theorem 1 into a `ViolatedConditionError`, and Hard Core Mapping raises it before any simulation
  (`static_program_gate.reject_violated_plan`), whether or not the sampled run would agree.
- **Open**: nothing is known of the condition, so the deployment stays with the sampled run and the reason is recorded
  (`open_reasons`). The status is `assumed`, `not_static`, or `undecided` for the findings of `report/undecided.py`: a
  value without an equality, an input without a declared range, a neuron without an identity, a reference that is no
  untiled IR, a run or an enumeration that stopped. A program form the check cannot read and a check that did not run
  leave the verdict open too. `LEFT_OPEN` names the rules whose findings rest on such an element.

What rejects and what does not:

| Case | Result |
| --- | --- |
| A condition of Theorem 1 (plan, executor or reference) violated | rejected, also beside open conditions |
| Only conditions of Proposition 2 fail | not rejected: every deployment still equals the single-pass plan |
| Real-valued weights (`weight_quantization` false), analytical or quantized TTFS, a float value program | not rejected: outside the theorem (`CheckDeclaration.scope_note`) |
| H8: the largest possible sum leaves the exact range of a golden-model executor | rejected: H8 holds a bound, as `window_sum` does |
| H8: that of another enabled backend | open (`backend_bound`): the theorem speaks of the golden model |

No configuration key turns the rejection off. The randomized harness breaks conditions on purpose: every arm that
switches a field off runs under `randomized/arms/arm.violated_plans_recorded`, which replaces
`static_program_gate.violated_plan_refusal`, so a pipeline run inside `Arm.engaged()` records the violation and goes on.
An arm's paired control runs under the rejection. Tests: `test_violated_and_undecided`.

## Conditions switched off one at a time (rework, package A)

`arms.SINGLE_CONDITION_ARMS` (`only/<condition>`) switch one condition of the exactness theorem off with every other as
deployed. H0, H1-theta, H5-collapse, R4 and H8 run on programs with the depth-balancing relay cores Soft Core Mapping
inserts (`Arm.relay_cores`). With relay cores every edge inside a segment spans one step, so a pass needs no pinned start
step and no delivery delay, and R1 or R2 switched off changes nothing: R1 (`_own_start_steps`), R2 (`_no_delivery_delays`)
and R6 run without relay cores, the executor's refusal of unequal delays off for both programs. A verdict also counts the
inputs whose largest output moves (`decisions_changed`), and `screen.single_conditions` reads the bars, the controls and
the decision count from the same rows (`scripts/random_deployments.py single`).

## Theorem 1's host condition (Wave 2 final unit ux, W49)

`host_condition.py`: Theorem 1's host condition (deterministic, batch-invariant host kernels on one device and dtype)
checked by the sampled run. `host_kernel_replay()` arms the hook of the host ops' deployment seam
(`mapping/ir/types.HOST_KERNEL_REPLAY`, read by `ComputeOp.execute_on_gathered`, which the one host evaluator
`execute_compute_op_torch` calls): every call inside the block replays the same kernel, in the same context, on each
sampled input alone and once more on the whole batch,
comparing both with the batch's values at atol 0 (a NaN equals a NaN), with the random streams and a training-mode
module's buffers restored afterwards. The seam hands the replay copies (the input as it came in, taken before the kernel
runs, and the result) and every replayed call runs on its own copy, so a module that writes its input in place is
replayed on its own input and the deployment's output is the unarmed one. `HostConditionCertificate` names each
batch-dependent, nondeterministic or several-placement kernel (op id, name, kind, elements that differed); its status
is `outside_scope` where a kernel breaks the condition (the deployment is outside the per-sample certified scope by
name), else `not_checked` where the program holds host ops that no sampled certificate evaluated or a kernel only ran
on a batch of one (alone is then the batch call, so batch invariance is not checked; named, never a vacuous pass), else
`established`; `record()` is the deployment record's `host_condition` certificate row (backend `host`), passed only
where established. `host_condition_of(run, samples)` runs any deployed program's flow under the replay; a replay armed
inside another one feeds the outer one too. Hard Core Mapping arms it around its sampled certificates
(`pipelining/core/gates/host_condition_gate.py`); it never refuses. The operand certificate keeps its whole-golden
batch-of-one spot check of the first two samples (the golden costs about 11 s per call on ViT-Lite-7/4, fixed overhead)
and adds the host-kernel edge (`HOST_ALONE`): every sampled input alone through every host kernel the golden runs, its
reading carried as `OperandProgramCertificate.host_condition`. One rule for both edges (`judged_edges`): `HOST_ALONE`
never fails the program, it is the host condition's reading, carried by name; `BATCH_OF_ONE` fails the program unless
the replay names its cause (status `outside_scope`), in which case it is that condition's reading too. A batch-dependent
host kernel on an operand program is thus outside the per-sample certified scope by name, never an unnamed stop of
Hard Core Mapping, while batch dependence outside every host kernel still fails the certificate.

[U-PS] Where the program declares `host_kernel_evaluation = per_sample` (`mapping/support/host_kernel_evaluation.py`),
the seam evaluates every host kernel one sample at a time and hands the replay that declared kernel, so the replay
reads the condition established by construction (still measured, never assumed: alone and on the batch, at atol 0);
the certificate keeps the declaring op ids (`per_sample_ops`), its established verdict names the declaration and the
record's detail carries them. Absent the declaration, nothing of the certificate or its record changes. The operand
certificate's NF edge reads the NF twin as the program evaluates its host kernels (`twin_as_program`).

## Dependencies

`program_check/` reads the mapping stack (the identity builder, placements, `pass_timing`'s executed latencies, carried nodes and delays, `phase_channels`' channel tables, `executed_reads`' slice deliveries, bank reads and memo derivations, the residency tiles and pool), the stage loop's `enumerate_execution_stages`, `spiking/compute_boundary.publishes_boundary_train`, the spike-source spans and the integer law's bounds; the Hard Core Mapping step calls it through `pipelining/core/gates/static_program_gate.py`, which refuses a plan that violates Theorem 1.

torch + `spiking.segment_forward` (the NF reference walk). Consumers: the SCM
parity gate and the simulator steps (PR44/45) feed executor-specific count
gatherers; the `spike_count_parity_samples` config knob (registry:
entries_execution) sets the sample budget.

`randomized/leaking/`: the membrane leak of the randomized deployments. `declared.py` draws an instance's amount and puts
the keys into its semantics' config; `stepwise.py` runs the network step by step in integers, without cores, passes,
relays or start steps, and the leak arms (`on_leak_shift`, `on_leak_step`, relay cores on) judge the identity program
against it and the deployment against the identity program. `arms/leak_switches.py` holds the three faults
(`leak-order`, `leak-split`, `leak-state`). `program_check/unit_forms/leaks.py` holds the static rule (`leak_lattice`,
H8); a declaration outside `declaration.LEAKING` is refused, and Proposition 2 is not claimed under a leak. The run on
source names compares the leak its neuron update runs with the declared one and shows that each neuron takes its
whole charge once per step of its own window; the enumerated kernel shows that the step ends with the leak, after the
reset, from the declared start.

The per-event arms (`on_event`, `on_event_leak_shift`, `on_event_leak_step`) draw streamed LIF on per-event cores, with an
unbounded membrane or ODIN's 8-bit unsigned one (`instance.EVENT_SEMANTICS`, which no other arm draws). `stepwise` runs
their network event by event. `arms/event_switches.py` holds nine faults (`EVENT_FAULTS`), one per kind: the rank order in the
fold and in the plan, another neuron's, step's or image's events, a visit of the whole batch, a leak that needs an event, a
spike that keeps its surplus, and a split fan-in.

`randomized/` reads the mapping stack (mappers, IR mapping, packing through
`pipelining.core.simulation_factory.build_hybrid_mapping_for_pipeline`), the
executors (`models.spiking.hybrid`, `chip_simulation.value_run`,
`chip_simulation.ttfs`, `chip_simulation.simulation_runner`), G2's integer readout law
(`mapping.export.law_solver`, `chip_simulation.value_run.int64_golden`) and the registry's
decision classes (`config_schema.registry`); nothing in the toolchain imports
it. Its hypothesis-off switches patch one toolchain guard for the duration of
a run (`arms.Arm.engaged`) and never outside it.
