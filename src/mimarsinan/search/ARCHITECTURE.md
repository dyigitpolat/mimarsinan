# search/ — Multi-objective architecture + hardware search subsystem

Provides the search framework the pipeline's architecture-search step uses to
co-optimize model architecture (NAS) and neuromorphic hardware platform
choices. Central abstractions: `SearchProblem` (validate/evaluate a candidate
configuration), `SearchOptimizer` backends (NSGA-II, AgentEvolve LLM,
compilagent session) that produce a `SearchResult` of `Candidate`s over a
declared `ObjectiveSpec` set, and `SearchSpaceDescription` — the single source
of truth for the joint NAS + HW search space, rendered per backend.

## Key files
| File | Purpose |
|---|---|
| `problem.py` | `SearchProblem` protocol (validate, validate_detailed, evaluate, constraint_violation, meta), `ValidationResult` carrying failure details, and `CandidateInfeasibleError` — the typed candidate-dependent failure optimizers convert to penalties while everything else aborts |
| `constraints.py` | [C3] Typed feasibility constraints: a deployment constraint shapes the FEASIBLE REGION, so a violation belongs in the optimizer's own constraint channel — typed, with the measurement that explains it — rather than as a pipeline exception a run discovers after it has already picked a winner. `onchip_floor_violation` reports the on-chip parameter floor as a `ConstraintReport` whose `violation` is the SHORTFALL, a gradient the optimizer can descend (a near-miss ranks above a candidate that put almost nothing on chip); a floor of zero is no constraint at all rather than a zero-width one. The downstream pipeline gate stays as defence in depth. |
| `option_axes.py` | [C3] Deployment OPTIONS as decision variables — placement, schedule policy, weight width, pruning fraction — where promoting one is a DECLARATION, not code: `build_option_axes` derives each axis' section, legal values, bounds, label and documentation from the config-key registry, so the search never duplicates the configurability SSOT and a key the registry cannot describe as a range is refused at declaration time rather than becoming an axis a candidate never varies along. An axis carries exactly one shape — `choices` (index-coded, the arch-option pattern) or `bounds` (numeric, integral when the registry says INT) — because both would be two encodings of one axis and neither would be an axis at all; `decode_option_value` clips, never wraps. `candidate_option` is the ONE reader of a candidate's `deployment_options`, so a searched option and a merely-declared one are never told apart by hand at a call site. |
| `results.py` | The legacy PROJECTION of `deployment_record.objectives` — `ALL_OBJECTIVES` is that registry's search catalogue rendered as the frozen `ObjectiveSpec(name, goal)` tuple every optimizer indexes (byte-equality pinned by test); `resolve_active_specs` resolves the ACTIVE registry specs (what an evaluation must READ off a view) and `objectives_for_mode`/`resolve_active_objectives` project them, all FAILING LOUD on an unknown or mode-unavailable objective (the silent drop is gone); the per-search-mode DEFAULTS stay here (a search policy, not a record fact), together with the `Candidate`/`SearchResult` containers ([TS1] `SearchResult.ledger` is additive-optional — a run nobody metered seals none, and an artifact written before the accountant existed still loads) and the ONE minimax ranking (`rank_objective_rows`/`order_by_minimax_rank`, and `select_minimax_rank` on top of it) that candidate selection, the reported Pareto orderings, and the live panel's front all read ([TS2] plus `nondominated_front` — the pure Pareto rule a backend with no front of its own selects with; equal rows both survive) |
| `search_space_description.py` | `SearchSpaceDescription` SSOT for the joint NAS + HW space (`CORE_DIM_GRANULARITY`), with renderers to AgentEvolve prompt schema/example/constraints and compilagent levers |
| `search_space_compilagent.py` | Renders a `SearchSpaceDescription` into compilagent `Lever` tuples and derives sampled integer candidates per HW dimension |
| `patch_borders.py` | `get_region_borders`: standalone patch-region border computation utility (no in-repo callers) |
| `evaluators/` | Fast NAS accuracy evaluators: one-epoch `FastAccuracyEvaluator` and `ExtrapolatingAccuracyEvaluator` with parametric learning-curve fitting |
| `optimizers/` | `SearchOptimizer` interface and backends: pymoo NSGA-II, the AgentEvolve 1.0 package (`agent_evolve`: `agent_evolve_package/` gives the run's space as typed value ladders with their registry cards and runs the package under its own interpreter, named by `arch_search.agent_evolve_python` or `AGENT_EVOLVE_PYTHON` through `common.env`), the in-house AgentEvolve LLM loop (`agent_evolve_legacy`), compilagent session (with `MimarsinanLayoutBackend`), compilagent's repair layer (`compilagent/repair/`: an archetype harness rewrites a model the conversion refuses, and `certification/repair` checks every candidate), shared LLM utilities (`llm/trace.py` is the ONE model-call path both LLM drivers make their requests through, `llm/trace_format.py` how an exchange is shown, [TS3] `llm/usage.py` the `LlmUsageAccumulator` that counts what those requests spent), [TS1] `budget.py` (the `EvaluationBudget` accountant, `BoundaryStop`, `LlmUsage`, and the `ResourceLedger` a run seals — see "What a search spent" below; the package `__init__` re-exports nothing so this leaf stays importable from `results.py` and the problems without dragging the backends in), `pymoo_bridge.py` (everything the NSGA-II driver says in pymoo's vocabulary — seeded sampling, the goal-carrying ↔ minimize-everything objective translation, the front in user space, and pymoo's history as the report's own 1-based rows — so the driver file describes the SEARCH), [TS2] `sampling_optimizer.py` (the non-evolutionary backends: the `SamplingStrategy` protocol and its `RandomStrategy`/`SobolStrategy`/`GridStrategy` streams behind ONE `SamplingOptimizer` driver — batch = the shared generation frame, the TS1 accountant does the counting, and the front is `results.nondominated_front`) and `catalog.py` (the optimizer CATALOGUE: the seven backend ids and their labels, in a leaf carrying no backend imports so `gui` and `pipelining` can both read the one list), and `search_events.py` — the live search-event channel's SSOT (the `emit_search_event` envelope plus the `generation_start`/`candidates_generated`/`generation_complete`/`search_complete` frame constructors). The classical and LLM backends BUILD their generation frames there, so the panel's vocabulary cannot fork; emission is telemetry and degrades through `best_effort`. The compilagent introspection surface is DERIVED from `deployment_record.introspection`'s registry: one read-only tool per payload the candidate view can answer, each response carrying its `payload`/`payload_version`, so registering a payload reaches the agent without a hand-written tool. These modules import the introspection types and NOTHING from `mapping` (AST-pinned) |
| `problems/` | Concrete problems: `EncodedProblem` (vector-encoded) protocol and `JointArchHwProblem` for joint architecture + hardware co-search — see "The problem surface" below — and `deployment_plan.py`, one network's per-layer deployment plan on one chip (the cost-only mask `multiplexed_layers`, one yes/no per bank-backed layer, priced by a caller's callable), and `partition/`, the planners that cut a program larger than the chip into groups that share a load (see "Partition planners") |

## The problem surface

`JointArchHwProblem` answers two questions, each with exactly one implementation.

**Which chip is this candidate?** — `platform_resolver`, an injected
`Callable[[overlay], resolved_platform]`. The pipeline step curries the
DEPLOYMENT's own `build_platform_constraints_resolved` over the run's declared
platform (`make_platform_resolver`), so a candidate chip is that resolution with
only the searched declarations overlaid: core dimensions (snapped to
`CORE_DIM_GRANULARITY`), `target_tq`, and the platform's bias capability stamped
onto the new core types. Nothing is hand-carried, so a resolver key added
tomorrow (a scheduling policy, a NoC floorplan derivation) reaches the search for
free, and the searched chip cannot differ from its deployed twin. The resolution
is a FIXPOINT, so every entrance passes through it unconditionally:
`decode` (the encoded optimizers), `_resolved_configuration` at the
`evaluate`/`validate_detailed`/`constraint_violation` boundary (the LLM
optimizers, which declare platforms as JSON rather than vectors), and the base
itself (`fixed_platform_constraints` == the empty overlay). The resolver takes
no mode switch: it once omitted `allow_neuron_splitting` for the search only,
and since `ChipCapabilities` reads an absent permission as DENIED, candidates
were scored on a chip that could not split neurons while the run deploying them
could — a searched chip must resolve exactly as the same chip declared by hand.

**What is this candidate worth?** — one path, `_resolve_model` → `_resolve_layout`
→ one `CandidateStaticView` → `{spec.key: spec.value(view)}` over the ACTIVE
registry specs. Where the candidate's encoder sits is asked in exactly one
place (`candidate_encoding_placement`, over `candidate_option`): validation,
evaluation, the layout seam and the on-chip fraction all read it, so no path
can score a candidate under a placement another path did not use. The view's facts (model build → layout collection → packing
census) are computed once and only when an active axis needs them:
`_requires_fragment` asks the registry — via `candidate_probe_without` — whether
any active axis goes unavailable without a fragment, so accuracy is trained
exactly where the mode carries the axis and the mapping is skipped when no axis
reads a layout. [N0] The view carries the `physics` and `quantity_context`
fragments off the CANDIDATE's own resolved platform
(`joint/candidate_fragments.py`: `candidate_fragments` reads
`pcfg["platform_physics_resolved"]` + `candidate_context_from_platform`;
`compute_onchip_census` adds the host/on-chip param+MAC split through the
deployment's own estimator, gated on `_requires_fragment("quantity_context")`
and memoized on the hardware-only fixture) — the axis gate
(`resolve_active_specs(physics=...)`) and the view extraction must answer from
one source, or an admitted priced axis raises at extraction on every candidate.
[W08] On a chip declaring `onchip_arithmetic`, `with_lane_work` adds the lane work
the declared lanes run on the candidate's model (`mapping.lanes.output_stage.planned_lane_ops`,
the lane plan's estimate) to the program facts, so the candidate prices the lane
block, its work and the chip-only energy by the record plane's rule. The plan reads
the model's mapper graph under the value-domain packaging (`value_mapper_repr`, a
copy converted as Torch Mapping converts a value-domain run, memoized on the
hardware-only fixture), built only where the lanes run: the candidate's layout
itself still converts with the spiking default, and the output stage says its
layout and host census are the lane-free shape's.
[E1/E2] The same file derives what the candidate's PASS STRUCTURE implies:
`candidate_program_facts` returns the executed wall (`candidate_latency_steps`
applies `chip_simulation.stage_timesteps` — the runner's own rule — to the
candidate's per-execution-stage latencies) and the programming census
(`candidate_programming_census`, `deployment_record.build.payload_sizes`'
one census: the evaluated cores over every pass, plus cores/bytes over
the passes that actually install weights, under the DEPLOYED residency law
`mapping.support.schedule.pass_planner.resident_passes` that
`mark_bank_residency` also reads). Both are ABSENT together when there is no
pass structure, so the terms multiplying them refuse by name instead of
pricing zero. `cores_allocated` is the census's per-pass cores summed
(`pass_cores`: every core a pass allocates), the meaning the record gives it;
it equals `segment_cores` except on a wavefront program, whose heads allocate
dark cores (loaded, never evaluated) that `segment_cores` leaves out [U-N].
Payload bytes go through the record's own
`deployment_record.build.payload_sizes.params_bytes`, and stay absent when the
platform declares no weight width. [H2] The same facts also size the CARRY of
the planned program: `candidate_program_facts` runs the record's own
`carry_census_from_spans` over `carried_softcore_spans` (pass membership +
wire-census adjacency) under the run's transfer discipline (`pass_transfer`,
resolved by the deployment's `run_pass_transfer` and handed down by the search
step) — a sealed structure with nothing crossing claims KNOWN ZEROS (a
single-pass program is the best carry, never an unknown), while a missing
census, discipline or layout keeps the quantities absent. [U-LIF2 W11, W12] The
problem holds the run's resolved `window_firing` (`firing_semantics_kwargs`,
the search and its fidelity twin alike): a stage that integrates then emits is
priced (D + 1) T + D from its wiring depth (`execution_stage_depths` over the
wire census; refused by name without it), and the candidate's neuron terms read
`neuron_cycles_per_window` (2T under integrate then emit).
Model construction lives in `joint/model_build.py` (`build_raw_model`,
`convert_to_mapper_repr`), which the hook delegates to. [M10] Both build and
convert under the problem's `DeployedConversion` (the run plan's packaging
contract and `decompose_leaf_modules`, resolved by the factories' one helper
`deployed_conversion_of`; both live in `mapping/platform/packaging_contract.py`,
and the on-chip constraint and census estimate under the same object), so the program a candidate is priced as is the
program the pipeline deploys (a value-domain LeNet-5: 983 softcores, where the
spiking default built 198); `core_semantics`, which selects that contract, is
not a searchable option axis (`REFUSED_OPTION_AXES`). [P] `build_raw_model`
applies the RUN's DECLARED pruning to every candidate model
(`joint/candidate_pruning.py`): `prune_sparsity` runs the deployed
`prune_perceptron_chain` itself (weight-independent counts — candidate shapes
== deployed shapes by construction); the pruning tuner's
`pruning`/`pruning_fraction` applies the mask floor-count shrink (the same
`mask_prune_count` formula, the same IO exemptions via
`build_boundary_ir_graph`, propagation folded to its conservative `max` —
the cascade's weights-dependent harvest means the deployed program is never
LARGER, a stated upper bound); foreign `prune_criterion` values keep shapes
(same statement at zero elimination); pre-fusion candidate norms are sliced
to the kept channels. Pruning is NEVER a decision variable: `option_axes.
REFUSED_OPTION_AXES` refuses `pruning`/`pruning_fraction`/`prune_sparsity`
by name at declaration time (accuracy impact unmodeled at candidate time),
and the dead searched-pruning reader (`candidate_pruning_fraction`) is gone. [N3] When a NoC axis
is active (`_requires_fragment("noc_fragments")`), `_walk_candidate` walks
with `collect_wire_census=True` (its `CandidateWalk` also carries the walk's
runs, `residency_rules.spec_runs`, which `_pack_candidate` and the NoC plan
read, so every plane plans the builder's segments [U1 W9]) and
`candidate_fragments.collect_candidate_noc`
plans+packs every pass under the candidate's OWN capability bits
(`layout_kwargs()`, the packing-census discipline) — the resulting
`LayoutNocFragments` ride `CandidateLayout.noc` and the view's `noc_fragments`
fragment, which the objectives layer prices through the SANA-FE wireload
estimator. A hardware-only search reuses the candidate-INDEPENDENT model
and its mapper representation, never its layout: tiling is a function of the
candidate's core geometry, so each candidate is packed on the chip it actually
declares. The validation cache is an optimization, not a dependency — an evicted
entry is re-resolved rather than scored off something stale. Scoring SEEDS the
world (`torch.manual_seed(accuracy_seed)` per candidate) so a candidate's score
is reproducible; that reseed is confined by the pipeline step, which runs the
whole search inside `pipelining.determinism.isolated_rng_stream` — a
search chooses a configuration and must not re-roll the weights the run goes on
to deploy. Every
candidate-scoped failure comes back as a typed `CandidateFailure` that the
boundary renders once — an invalid `ValidationResult` in the validate path, a
`CandidateInfeasibleError` (or a scored penalty, for packing infeasibility) in
the evaluate path — while problem-level breakage propagates untyped and aborts
the run. [TS4] A packing failure STATES ITS CLASS: `joint/layout_hook.py`'s
`_packing_failure` prefixes the refusal with the packer's verdict
(`mapping.packing.infeasibility_proofs`), so a failure census separates chips
that provably cannot host the program from packs the greedy engine refused
instead of counting one bucket. The class is PROPAGATED, never recomputed
there — a scheduled program reuses cores across passes, so a flat pack's cell
proof does not transfer.

**What does this candidate LOOK like?** — `candidate_layout(configuration)`
returns the `CandidateLayout` (chip, softcores, packing census, view) an
evaluation throws away, off the very same `_resolve_model`/`_resolve_layout`
path. It is the introspection seam the compilagent layout backend renders its
agent-visible payload from, so an agent cannot be shown a chip or a number the
search does not use. The backend does not RENDER those facts itself: it wraps
the returned census in `CandidateLayoutView.packed` (the packing is handed over,
never redone) and serves it through `deployment_record.introspection`'s
registry, so the payload shapes are declared and versioned and the optimizer
imports nothing from `mapping`. [TS1] It is a real evaluation and charges as
one (see "What a search spent"): the seam has no cache, so an agent that
introspects rather than evaluates spends the budget it consumes.

## What a search spent

[TS1] A campaign compares optimizers at EQUAL SPEND, so the currency has one
definition and one place that counts it: `optimizers/budget.py`. That module
doc and this section are the authority on the charging law; the TS1 section of
`docs/thesis_support_source_plan.md` is written FROM them.

The currency is the candidate IDENTITY (`json_key` of the resolved
configuration): a DISTINCT evaluation is the evaluator work that identity
costs the first time the run spends it, and every later ask about it is a
DUPLICATE — a call that bought no new candidate, whether a cache answered it
or an uncached channel resolved it again. A problem answers about a candidate
through several CHANNELS, named in `joint/types.py` — `constraint_violation`
screens it, `evaluate` scores it, `validate_detailed` answers a backend
directly, `candidate_layout` lays it out for an agent to read — and they all
walk the same `_resolve_entry` resolution, so they all charge.
`charge_evaluation` ROUTES (already spent → duplicate; unspent and about to
run → distinct; unspent and cache-answered → nothing), which is what makes
several channels safe: the first to spend the work pays, the rest find it
already paid, and one candidate is never priced twice.

Where each channel charges is decided by where its work becomes unavoidable:

- `joint/validate.py` charges past its caches AND past the declaration-only
  `validate_fn` check, because that is the point where a full resolution is
  about to run. It also charges its three cache-hit returns, so a driver that
  re-proposes REJECTED candidates reports duplicates exactly as one that
  re-proposes accepted ones — the DISTINCT and DUPLICATE axes cover the same
  channels or `duplicate_rate` cannot be compared across optimizers. It takes
  the channel from its caller (`validate_detailed(..., channel=...)`), because
  the ask belongs to the seam the driver actually called, not to the helper
  that happens to resolve it.
- `joint/evaluate.py` charges only its objective-cache HIT: the one ask that
  never reaches `validate_detailed`. Charging its miss too would price one
  proposal twice, since the miss goes straight on to the validate seam.
- `joint/constrain.py` is the declared-constraint channel; a `constraint_fn`
  reading is a cheap predicate over the DECLARATION and charges nothing.
- `joint/validate.py::candidate_layout` charges unconditionally — the
  introspection seam keeps no cache, so every call really does the work. An
  agent that introspects instead of evaluating spends the budget it uses.

### The comparable axis is identities, not calls

`duplicate_rate` is the number a campaign ranks optimizers by, so it must
describe the SEARCH and not the driver's plumbing. Counted in CALLS it cannot:
NSGA-II asks through two channels per proposal (screen, then score), which puts
a structural ~0.5 floor under its rate — measured, pop 6 × gen 3 seed 0 on the
hardware-mode problem sealed 0.5556 while the driver re-proposed 2 of its 18
candidates (0.111). A single-channel driver with the same behaviour would have
sealed 0.111, and the two numbers are not comparable.

So the accountant counts ROUNDS of asking, per (channel, identity): a channel's
first look at a candidate joins the round that candidate's proposal opened, and
a channel asking AGAIN about a candidate it already asked about opens the next
round — the re-proposal. `identities_asked` / `identities_reasked` are sealed
beside the rate so an analysis can re-derive, pool, or normalize it, and
`evaluations_raw` / `evaluations_distinct` remain the call-level facts
(`evaluations_raw == 2 × identities_asked` for NSGA-II says exactly how many
channels it used). The rule is deliberately not "the previous ask was about
another candidate": a batching driver that screens a whole batch and only then
scores it re-proposes nothing, and must read 0.0.

Charging only the evaluate channel was measured to seal a ledger claiming ZERO
spend for a search whose every offspring was rejected at the constraint channel
(the R6 note's 72/72 ViT case), with the budget bounding nothing. Penalty
(infeasible) candidates ARE charged wherever they resolved: they consumed real
evaluator work, and forgiving them would subsidize a strategy that proposes
junk. What is NOT charged is work nobody did — and it is not charged
CONSISTENTLY, however the space wired the check: a candidate whose DECLARATION
does not resolve into a chip is refused before any seam, and a `validate_fn` or
`constraint_fn` rejection reads the declaration without building anything, so
neither the refusal nor the re-asks a cache later answers about that candidate
are evaluation calls at all.

`EvaluationBudget` only METERS: an exhausted budget never refuses an
evaluation. Stopping is each driver's decision at ITS natural boundary
(owner decision: boundary stop + exact ledger), asked through the ONE
`BoundaryStop` — a driver that read `budget.exhausted` itself would be a
second definition of the flag a campaign compares runs by. It is asked only
where the run would otherwise CONTINUE, so its `stopped` IS
`stopped_at_boundary`: NSGA-II asks in the generation callback and forces pymoo
termination there (`termination.terminate()` followed by
`termination.update(algorithm)`, because pymoo updates the criterion BEFORE
calling back, and the flag alone would buy one more generation), and the
sampling driver asks after each batch. The overshoot is not hidden: `ResourceLedger`
seals the EXACT spend (`wall_s`, raw/distinct counts, asked/re-asked identities
and the rate they derive, the declared limit, `stopped_at_boundary`, and the
`LlmUsage` an LLM driver reports), and analysis normalizes. Every fact in one ledger covers ONE
interval, so a driver seals it where its clock stops — for NSGA-II
immediately after `minimize`, which keeps the post-search front re-read (it
re-asks every front member) out of the duplicate rate a campaign compares.
`stopped_at_boundary` means the budget CUT THE RUN SHORT: a budget spent
exactly at the last generation, which the termination was ending anyway,
seals False, and `evaluations_distinct` against `budget_limit` says the rest.
`evaluations_raw` is a CALL count (`raw_calls`), so the same identity asked
through two channels reads as two calls, one distinct evaluation and — the axis
above — one round of asking. The
ledger carries no money by construction — dollars are priced research-side
from a price table, so a sealed run can be re-priced without re-running it.

[TS3] The LLM drivers stop at boundaries of their own, through that same
`BoundaryStop`. AgentEvolve asks at its BATCH (both
regeneration loops) and before opening a generation, so a proposal nobody will
evaluate is never asked of the model; compilagent asks in the one tool that
buys evaluations, and `run_candidate`/`run_candidates` then refuse
deterministically — an agent that keeps proposing simply gets nothing built.
Their `LlmUsage` is counted where the request is MADE: `_run_agent` hands
pydantic-ai a usage object and records it in a `finally`, so the retries inside
a run count request by request and a run that raised still reports the tokens
it spent; compilagent's agent loop belongs to the harness, whose per-run report
`UsageObservingHarness` reads off the event stream (the session summary carries
only the LAST continuation's).

A problem carries its accountant as `evaluation_budget` (`problem_budget()` is
the one reader, and it fails loud on a wrongly typed attribute), one accountant
per run; the pipeline step builds it from the run's `arch_search.
evaluation_budget` declaration, and absent budget is byte-identical to a run
before TS1, down to the serialized artifact.

### `EncodedProblem` is not a pymoo interface

`EncodedProblem` states the vector encoding in library-neutral terms —
`n_var` (dimension), `xl`/`xu` (box bounds as arrays), `decode(x) → config` —
and `SearchProblem` states the rest (`objectives` with per-axis `goal`,
`evaluate → {name: value}`, `constraint_violation ≤ 0` feasible). The pymoo
adapter lives entirely in `optimizers/nsga2_optimizer.py`. Porting to another
MOO library is therefore an adapter, not a problem rewrite:

| Contract | pymoo (`nsga2_optimizer`) | A non-pymoo host, e.g. Optuna / DEAP / scipy |
|---|---|---|
| n_var | `Problem(n_var=...)` | `len(bounds)`; DEAP individual length |
| xl / xu | `Problem(xl=, xu=)` | `scipy.optimize.differential_evolution(bounds=list(zip(xl, xu)))`; `trial.suggest_float(f"x{i}", xl[i], xu[i])` |
| decode(x) | called inside `_evaluate` | called at the top of the objective callable, on the raw vector the host proposes |
| objectives | `Problem(n_obj=len(objectives))`, minimized after sign-flipping every `goal == "max"` axis | Optuna `directions=[s.goal for s in objectives]`; DEAP `creator.create("Fitness", weights=...)` |
| evaluate(config) | `out["F"]` row, in `objectives` order | the tuple/list the host's objective callable returns, same order |
| constraint_violation | `Problem(n_ieq_constr=1)`, `out["G"]` | a penalty term, or the host's own constraint hook |
| CandidateInfeasibleError | caught per candidate → `invalid_penalty` row + warning | same: catch at the objective callable, return the host's worst-value row |

The integer/grid nature of the hardware variables lives in `decode`, not in the
encoding: every host may propose continuous vectors inside `[xl, xu]`.

[TS2] The DISCRETE grid behind those continuous vectors is the encoding's to
state, and `encoding.grid_vectors(cap=...)` states it: one coordinate per arch
index, per DISTINCT snapped core dimension (raw values between two granularity
multiples decode to the same chip, so enumerating them all would buy one
candidate many times), per integer count, and per option-axis value. It refuses
rather than truncates — a continuous option axis is refused BY NAME, and a
cartesian product above the caller's declared cap is refused naming both
numbers, because a shortened enumeration is not the exhaustive front anybody
asked for. `arch_search.grid_cap` declares that cap (default
`DEFAULT_GRID_CAP`).

## The live search channel

Every backend reports progress on ONE stream: `reporter("search_event", json)`,
built by `optimizers/search_events.py` and rendered by
`gui/static/js/search-live.js`, which dispatches on `event["type"]` and drops
anything it does not know — a frame invented outside those constructors is a
silently blank panel, which is exactly the state the classical optimizer was in
until it started emitting.

Frames both NSGA-II and AgentEvolve emit:

- `generation_start` — `gen`, `total_gens`, `phase`, `pop_size`, and the
  `{name, goal}` axes the panel ranks and colours candidates by.
- `candidates_generated` — `gen`, `count` (plus the LLM backends' `reasoning`).
  `count` is the batch this generation actually PRODUCED, never the configured
  budget: pin a dimension (`core_neurons_bounds: [256, 256]`) and duplicate
  elimination leaves fewer candidates than `pop_size`, which keeps its own field.
- `generation_complete` — `gen`, `valid_count`, `failed_count`, `pareto_size`,
  and the front's leading rows, INCUMBENT FIRST (`order_by_minimax_rank`): the
  preview is a truncation, never a ranking of its own. The two counts are that
  batch's own verdicts (feasible / infeasible-or-scored-penalty), so a search
  that is dying reads as dying.
- `search_complete` — the run totals and the size of the front handed over.

Generations are 1-BASED everywhere one `SearchResult` speaks about them: the
frames' `gen`, each candidate's `metadata["generation"]`, and the `history`
rows the search report plots — the classical backend's history used to
enumerate from 0 while its own candidate tags started at 1, so a single
generation answered to two ordinals in one artifact.

The LLM backends additionally stream per-candidate and per-call detail
(`candidate_result`, `batch_summary`, `llm_trace`, `compilagent_*`).

[TS2] The sampling backends emit the same triple per BATCH, with
`phase="sampling"` after the first (a drawn batch never evolved, and the panel
shows no pill for a phase it does not know). `total_gens` is the plan's own
batch count — the grid's size for an exhaustive run, `pop_size x generations`
for a drawn one — so a viewer is told what it is waiting for.

The classical optimizer emits at GENERATION granularity only: its candidates are
cheap and numerous, so a per-candidate stream would be a thousand-frame flood
that costs more than the silence it replaces. Emission is telemetry and rides
`best_effort` — a dead monitor never takes a search down.

## Builder segments on the candidate plane (Wave 2 closure)

From the closure unit's step 1 (IE-1). `problems/joint/layout_hook.py`: `_walk_candidate` walks the candidate's layout
once (`problems/joint/candidate_fragments.CandidateWalk`: softcores, host segments, wire census, and the walk's runs,
`mapping/support/residency_rules.spec_runs`); `_collect_softcores` is its three-field view, and `_pack_candidate(runs=)`
plans the builder's segments. `problems/joint/validate.py`: `_resolve_layout` passes the walk's runs to the packing
census and to `candidate_fragments.collect_candidate_noc(runs=)`; the fragments carry them to the latency (the wire
census prices a pinned pass at its pinned span), the stage placements, the carry and the period census. Not wired here:
`deployment_record/introspection/scaling_ladder.py` (G8's ladder) calls `compute_mapping_stats` and
`collect_noc_fragments` without runs; its `ShapeCensus` walk can carry them.

## Dependencies
- `deployment_record` — the objectives registry (`OBJECTIVES`, `ObjectiveSpecV2`, `CandidateStaticView`, `candidate_probe_without`) that `results.py` projects and resolves through, the `chip_param_capacity`/`declared_core_capacity` formulas the joint layout hook computes candidate chip capacity with, and the introspection registry (`INTROSPECTION_REGISTRY`, `CandidateLayoutView`) the compilagent backend serves every agent-visible payload from — fed from the problem's own `candidate_layout` census via `CandidateLayoutView.packed`, so the agent surface is a projection of the scored layout rather than a second one. One-way: `deployment_record` never imports `search`.
- `mapping` — layout types (`LayoutSoftCoreSpec`, `LayoutHardCoreType`), `LayoutVerificationStats`, `ChipCapabilities`, `compute_mapping_stats`, and platform mapping params, used by the joint problem's layout hook/validation. Coalescing-config normalization is NOT among them: a candidate platform is normalized once, by the deployment resolver the problem is handed. `optimizers/compilagent` imports none of it (AST-pinned): it reaches the same facts through `deployment_record.introspection`.
- `data_handling` — `DataProviderFactory` / `DataLoaderFactory` powering the evaluators' train/validate loops.
- `torch_mapping` — `convert_torch_model` to lower candidate models into layout IR inside the joint problem's layout hook.
- `common` — `best_effort` wrappers for non-fatal reporting/trace paths in optimizers.
- `gui` — `to_json_safe` (guarded import) for JSON-safe payloads in compilagent backend tools.

## Dependents
- `pipelining` — the architecture search step and helpers construct `JointArchHwProblem`, `SearchSpaceDescription`, and the optimizer backends, and inject the `PlatformResolver` (the deployment's own platform resolution) the problem builds every candidate chip with.
- `gui` — wizard schema imports `ALL_OBJECTIVES` / `ACCURACY_OBJECTIVE_NAME` to present objective choices.

## Exported API
`__init__.py` re-exports the core contracts:
- `SearchProblem`, `ValidationResult` — problem interface and feasibility result.
- `CandidateInfeasibleError` — typed candidate-dependent infeasibility (optimizers penalize, everything else aborts).
- `ObjectiveSpec`, `Candidate`, `SearchResult` — objective and result containers.

Optimizers, evaluators, and concrete problems are imported from their
subpackages (`search.optimizers`, `search.evaluators`, `search.problems`).

## Partition planners

`problems/partition/` decides where the wavefront groups of a program end, how many copies each layer holds and which
layers stay on the chip, and states the answer as the platform keys `wavefront_group_ends` and `layer_copies`
(`PartitionPlan.declaration`). `PLANNERS` holds five planners behind one call, `PartitionProblem -> PartitionPlan`:
`layerwise`, `greedy`, `genetic` (COMPASS's search with its published parameters), `exact` and `stationary`. All cut
between levels, take a group's copies from one rule (every layer holds `ceil(instances / passes)` copies, at the number
of passes of least time, `spans.Spans.best`) and share the caller's times (`PlanTimes`: a programmed byte, a pass with
its barrier, a value that crosses the chip boundary). So two plans differ in the partition alone.
`PlanTimes.of(physics, value_bits=)` reads the times as the pricer does: a store of declared memory devices, or the
host's memory over its link, gives a carried value its time per byte (`t_store_per_byte`, the link's stage) and bounds
the write port. A store over a link with a time per transfer is refused by name, because the planners count no
transfers. `ChipCores.carry_buffer` states whether an on-chip buffer keeps a group's own values.

- `instance.py`: the program as units of levels, and the cores and bytes of a layer's copies, read off the packer. A
  chip of several core types and a layer of two levels are refused by name.
- `wave_count.py`: the passes of a group by the planner's own wavefront rule, without composing the group. More copies
  never take more passes, so a counted option bounds every option of fewer copies.
- `exact.py`: a dynamic program over the cut positions. For a fixed number of cores held by stationary layers the
  groups' times add, so each number is one program, and `solve` counts passes only where a best plan uses them. `exact`
  takes the program without stationary layers and the one loaded once; `stationary` takes every number of cores.
- `plan.py`: the plan's time by the toolchain's rules (a program whose layouts fit side by side is written once). It is
  the pricer's time of the declared plan (`tests/unit/search/partition/test_planner_and_pricer.py`).

The exact plan is never slower than another planner's at the same cut positions, copies rule and times
(`tests/unit/search/partition/test_planners.py`, against brute force on small programs).
