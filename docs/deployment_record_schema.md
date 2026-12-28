# DeploymentRecord — the W4.1 schema specification (stage 0, for owner review)

2026-08-10 · deployment-formalization program, workstream W4 · status: **stages 0–6 IMPLEMENTED and merged** (the sign-off checklist at the end
remains open for the owner; the two proposed coefficient bands are implemented as
specified and pinned by test, so amending them is a one-line change plus a pin update)

This document specifies the typed, versioned, provenance-carrying artifact that makes the
thesis-§2 deployment model concrete in the software: **a deployment is a schedule** — ordered
passes over the alternating NeuralOps/ComputeOps structure, each pass reprogramming or reusing
core-resident weights with a banded cost model for the difference; pass count, area, energy,
latency, and throughput emerge from workload × topology × hardware constraints × deployment
options. Today those quantities live on three disconnected surfaces (measured `CostRecord`,
static-mapping stats, physical coefficient bands) or are computed and dropped. The record is
**a join and a registry**, not new measurement.

Design theses:

1. **One artifact, sealed.** `deployment_record.json` per run, assembled from fragments the
   producing steps already compute, validated against a plan-derived required-fragment matrix,
   written by a new terminal pipeline step. Fail-loud: a record that cannot seal is a defect.
2. **Provenance is structural.** Every fragment group carries
   `Provenance{kind ∈ measured|modeled|derived|declared, producer, step}`; modeled values carry
   `(low, nominal, high)` bands with a written basis. No proxy is ever presented as a
   measurement.
3. **Same shape at two completenesses.** A search candidate populates the static fragments
   only; a pipeline run seals the complete record. "Is this objective/introspection payload
   available" ≡ "is its backing fragment populated" — the honesty discipline made structural.
4. `DeploymentPlan` stays configuration-only. The record is the *measured* artifact, keyed by
   the plan (`cell_key` + `config_digest`).

Module home: new top-level `src/mimarsinan/deployment_record/` (near-leaf: `pipelining`,
`search`, `gui` import it; it imports `mapping`, `chip_simulation`, `certification`,
`config_schema`, `common` only). Subpackages: `schema/`, `build/`, `cost/`, `objectives/`,
`introspection/` — every file ≤300 LOC.

---

## 1. Artifact, versioning, identity

- Filename: `deployment_record.json`, in the run's working directory, written atomically.
- `DEPLOYMENT_RECORD_FORMAT_VERSION = 3`, duplicated top-level for cheap sniffing. [composed head] Format 3 holds both named
  changes since the base: U-HOST2's raw host wall named apart (the version 1 rule below) and U-LIF2 W7's run's
  `lif_window_firing` in the identity with each pass's dependency depth. A format-1 record is migrated explicitly on
  read (`migrate_format_1`: `VERSION_1_RULE`, then no window firing and no depth stated, read as what it ran, firing
  while integrating with one level a pass). A format-2 record is refused by name: each unit sealed its own format 2
  on its own tree only, never a record of record, and one number does not say which.
- `from_dict` **rejects** unknown fields and wrong versions (the `CostRecord.from_dict`
  discipline). Schema evolution = version bump + explicit migration, never silent tolerance.
- [U-HOST2] Version 2 names the sealed raw host wall apart from the per-inference `host_ops_s` quantity
  (`timing.latency.host_ops_s_raw_total`) and seals `host_ops_s_per_pass` per inference. The one stated rule a
  version 1 record is read by (`schema/record.py` `VERSION_1_RULE`, applied by `DeploymentRecord.from_dict`):
  a version 1 record is read as version 3: timing.latency.host_ops_s (the raw total over the whole run) becomes
  host_ops_s_raw_total with its value, host_ops_s_per_pass (per call in version 1, never per inference) is withheld
  as None, and every other field is read as sealed. Any other version refuses.
- [U-HOST3] A format_version is read exactly (`common/refusal/format_version.py`: an int, never a bool, a float or
  a string; 1.5, 1.0, "1" and True refuse by name), by the record and by every other reader of a version (the sealed
  physics, a physics profile, a host description, a cost record, a cost report, a floor book, an area component, a
  lane block). The fields `VERSION_1_RULE` reads (`schema/record.py` `VERSION_1_FIELDS`: identity.format_version,
  timing.latency.host_ops_s and timing.latency.host_ops_s_per_pass) are required of a version 1 record, its identity
  states version 1, and it does not already name host_ops_s_raw_total; else it refuses by name
  (`RecordVersionError`).
- [U-HOST3] The sealed physics (`identity.platform.platform_physics_resolved`, and every other sealed physics) states,
  where a row names a host, the description those rows were judged against: `host_origin` = `{kind: shipped |
  registered, name, path, sha256}` (`platform_physics/hosts/registry.py` `HostOrigin`; the digest of the
  description's JSON bytes; a shipped path is stated under the source root). At read-back the rows are judged
  against the description held under that digest (a shipped one in `hosts/held/<sha256>.json`, every version kept;
  a registered one while it stays registered), never against the description that holds the name now; a digest not
  held, an origin beside no row naming a host, and rows naming a host with no origin (a physics sealed before the
  origin seal) refuse by name. No record version changes: the field is serialized only where a row names a host.
  [U-HOST4] A description is identified by its digest (with its kind and name), never by its path: one digest held
  at two paths is one description, and the stated path stays in the record as stated text.
- All schema types are frozen dataclasses (repo idiom); JSON-safe `to_dict`/`from_dict`.

```python
RecordIdentity:
    format_version: int              # == 3
    run_dir: str
    cell_key: str                    # CertificationCell (firing × sync × backend axes)
    mode: str                        # spiking_mode / mvm dispatch string
    model_type: str;  model_name: str
    workload: str                    # ResolvedWorkloadProfile key
    config_digest: str               # sha256 of canonical deployment-config JSON
    platform: Mapping[str, Any]      # platform_constraints_resolved VERBATIM
                                     #   = the thesis' target-system contract
    deployment_options: Mapping      # max_schedule_passes, weight_bits,
                                     #   target_tq, T, tolerances
    created_at: str                  # ISO timestamp
    window_firing: Optional[str]     # [U-LIF2] lif_window_firing the run resolved (None away from synchronized LIF)
```

## 2. Fragment schemas

### 2.1 Schedule — the thesis' program, mirrored 1:1 from `HybridHardCoreMapping.stages`

```python
ComputeOpRecord:                     # one per host ComputeOp stage
    stage_index: int                 # position in the stage program (execution order)
    name: str;  op_type: str
    output_width: int
    wall_s_total: Optional[float]    # measured host wall (StageTimer); None until timed
    invocations: Optional[int]       # the timed calls the wall covers; None until timed
    samples_per_call: Optional[int]  # [U-HOST] the samples each timed call carried, as the runner stated them;
                                     #   serialized only when timed (an untimed op keeps its bytes)

SegmentCoreRecord:                   # one per hard core of a neural segment
    core_index: int
    axons: int; neurons: int         # physical geometry
    axons_used: int; neurons_used: int
    cells_used: int                  # programmed weight cells (CoreOccupancy semantics)
    params_bytes: int                # ceil(cells_used × weight_bits / 8) — exact, derived; a per-axon
                                     # core adds its sign register, ceil(sign_register_rows / 8)
    connectivity_entries: int        # compressed axon-source span count
    static_delay_levels: Optional[int]
    sign_register_rows: Optional[int]  # declared-only: the used rows a per-axon core's per-row sign
                                     # register signs (unset, and absent from the JSON, per-synapse)

SegmentRecord:                       # one per (neural segment × pass)
    stage_index: int; segment_index: int; pass_index: int
    pass_reason: "initial" | "capacity_overflow"      # pass_index>0 ⇒ capacity_overflow
    programming: "reprogram" | "resident"             # from schedule_weights_resident
    bank_ids: tuple[int, ...]
    cores: tuple[SegmentCoreRecord, ...]
    params_programmed: int           # Σ placement areas (0 when resident)
    params_unique: int               # weight-stationary ideal
    params_bytes: int                # Σ core params_bytes (0 when resident)
    connectivity_entries: int
    static_latency_levels: int       # dependence-level currency (LayoutVerificationStats)
    dependency_depth: Optional[int]  # [U-LIF2] levels of the pass by its cores' in-pass reads (unset: format 1)
    window_arrivals: Optional[int]   # [U-LIF2 r6] producer windows its neurons integrate early, neuron-weighted
                                     # (a wire that skips a level without a relay; unset where none)

ScheduleRecord:
    stages: tuple[SegmentRecord | ComputeOpRecord, ...]   # program order
    pass_count: int                  # cross-checked vs layout stats at seal
    sync_count: int
    reprogram_passes: int; reuse_passes: int              # deployed classification
    params_reloaded: int             # IR-level plan figure (provenance "planned@scm")
    compute_op_count: int
```

### 2.2 Placement — softcore→hardcore, banks, tiles

```python
SoftcorePlacementRecord:             # a pure read of soft_core_placements_per_hard_core
    ir_node_id: int
    segment_index: int; pass_index: int; hard_core_index: int
    axon_offset: int; neuron_offset: int; axons: int; neurons: int
    perceptron_index: Optional[int]  # REAL IR-layer identity
    weight_bank_id: Optional[int]
    bank_axon_range / bank_neuron_range: Optional[tuple[int, int]]
    split_group_id / split_fragment_index / coalescing_group_id: Optional[int]

BankRecord:      bank_id, rows, cols, params, placement_count   # sharing degree
FloorplanRecord: mesh_width, mesh_height, cores_per_tile, derivation: declared|derived
TileRecord:      tile_index, x, y, core_indices
PlacementRecord: softcores, banks, floorplan: Optional, tiles   # floorplan None w/o SANA-FE
```

### 2.3 Utilization / area — the two write-only reports, folded

```python
CrossbarUtilizationRecord:  # typed mirror of CrossbarUtilizationReport.to_dict(), 14 fields:
    cores_allocated, axons_used, axons_physical, axon_utilization,
    neurons_used, neurons_physical, neuron_utilization,
    cells_used, cells_physical, cell_occupancy,
    unusable_space, macs, weight_bits, programming_bits
    # programming_bits = cells_used × weight_bits: the weight cells only. A per-axon core's per-row
    # sign register is not in it; SegmentCoreRecord.params_bytes carries it (ceil(sign_register_rows / 8)).

LayoutStatsRecord:          # typed mirror of LayoutVerificationStats — all 34 fields, same names

UtilizationRecord:
    crossbar: CrossbarUtilizationRecord
    layout: LayoutStatsRecord
    relay_cores_inserted: int        # the currently-discarded depth-balancing return
```

### 2.4 Traffic — per boundary, per tile, per NoC link

```python
BoundaryTrafficRecord:               # REDUCED from flow_node_counts {node_id: (B, n)};
    node_id: int                     #   raw tensors are never persisted (reduced inside the
    producing_stage_index: Optional  #   gate scope, bounded memory)
    neurons: int; samples: int
    total_count: int; max_neuron_count: int

NocLinkLoadRecord:  from_x, from_y, to_x, to_y, packet_count
NocTrafficRecord:                    # SANA-FE scope, summed over segments/samples
    total_packets, inter_tile_packets, intra_tile_packets, input_path_packets,
    cross_tile_connectivity_edges, mapped_cross_tile_axons,
    link_loads: tuple[NocLinkLoadRecord, ...]

TrafficRecord:
    boundaries: Optional[tuple[BoundaryTrafficRecord, ...]]   # counts-observable + gate armed
    noc: Optional[NocTrafficRecord]                           # SANA-FE enabled
```

### 2.5 Timing + energy

```python
SegmentTimingRecord:  stage_index, timesteps_executed, sim_time_s
                      # sim_time_s INCLUDES NoC hop latency (charged by SANA-FE's C++ NoC)

LatencyDecomposition:
    programming_s: Optional[ModeledValue]    # payload bytes / bandwidth band — MODELED
    compute_steps: int                       # Σ timesteps_executed (measured; legacy latency_steps)
    compute_sim_time_s: Optional[float]      # Σ sim_time_s (measured, includes NoC)
    host_ops_s_raw_total: Optional[float]    # Σ ComputeOpRecord.wall_s_total over the whole run (measured on the
                                             #   development machine): a labelled diagnostic, never priced
    host_ops_s_per_pass: Optional[float]     # the one per-inference host wall (stage_timing.host_wall: each op's
                                             #   wall over calls x samples_per_call, summed over the ops); None when
                                             #   untimed; a diagnostic, never priced
    sync_s: Optional[ModeledValue]           # sync_count × barrier band — MODELED
    note: str                                # explicit no-double-count statement

TimingRecord:  s_global, depth, per_segment (empty w/o SANA-FE), latency

EnergyTermRecord:  name, mj, kind: measured|modeled, band_mj: Optional[(low, high)], basis
EnergyRecord:
    total_energy_mj, mj_per_sample, sample_count          # SANA-FE measured
    breakdown: tuple[EnergyTermRecord, ...]
    energy_proxy_neuron_steps: int                        # derived; legacy continuity
    total_spikes: int
    synaptic_events: Optional[float]                      # measured arrivals per inference (mean over samples)
    # [U-S] a declared event census (event_census_samples > 0) seals its mean per inference here: beside
    # SANA-FE's fields, or alone on a run without SANA-FE, where total_energy_mj, mj_per_sample,
    # energy_proxy_neuron_steps and total_spikes are None, breakdown is empty and sample_count counts the census
```

### 2.6 Accuracy + adaptation

```python
AccuracyReadRecord:  metric, backend (hcm|nevresim|value_census|pipeline), samples,
                     kind: measured|carried, step
CertificateRecord:   name, backend, passed, neuron_windows_compared,
                     exact_match_fraction, max_abs_delta, detail
AccuracyRecord:      deployed: AccuracyReadRecord, reads: tuple, certificates: tuple
                     # "certified" = deployed read + FATAL gates green
                     # [W15] two more: static_program_check_theorem1 and
                     # static_program_check_proposition2 (backend "static", 0 neuron windows,
                     # exact_match_fraction = share of the theorem's conditions established,
                     # vacuous or not required (a condition "assumed" is not held; E1 lists it
                     # in assumed_conditions); detail = JSON: verdict, per-condition status,
                     # failures, assumed, assumed_conditions, reference, check and compile
                     # walls, compile_source).
                     # "failures" counts the violations per failed condition, "undecided" the
                     # findings that leave a condition open. A record exists only for a run whose
                     # plan violates no condition of Theorem 1: a violated one refuses the run at
                     # Hard Core Mapping (ViolatedConditionError), before this record is written.
                     # passed (static records) = the verdict reads "established on the
                     # program": every program condition and every statically checkable
                     # executor condition of the theorem holds for every input, relative to
                     # the identity program named by "reference": the IR at the declared
                     # geometry, or [E1] the IR at unbounded geometry where the ir-tiling
                     # condition holds (Theorem 1's identity program);
                     # the clauses in "assumed" (executor code: H0 dispatch, H8 operand, R6
                     # walk, stage-input local time, producer-local carry, per-core output
                     # windows, H8-staircase kernel, and [E1] dithered encode under a
                     # phase-dithered encode; reference: IR tiling where ir-tiling is not
                     # established, identity builder, and [E1] neuron-keyed identity builder
                     # where the reference is the IR at unbounded geometry)
                     # are not checked by the record and are tested by the sampled run.
                     # compile_wall_s is null when the mapping was loaded from the cache.
AdaptationRecord:    max_ft_pass_wall_s, ft_pass_walls (per-pass {label, wall_s} bundles)
```

### 2.7 The record

```python
DeploymentRecord:
    identity: RecordIdentity
    schedule: ScheduleRecord
    placement: PlacementRecord
    utilization: UtilizationRecord
    accuracy: AccuracyRecord
    timing: TimingRecord                 # static part always; measured parts optional inside
    traffic: Optional[TrafficRecord]
    energy: Optional[EnergyRecord]       # None ⟺ SANA-FE disabled and no event census declared
    adaptation: Optional[AdaptationRecord]
    provenance: Mapping[str, Provenance] # one entry per attached fragment group (seal-enforced)
    format_version: int = 3              # [composed head] version 1 is read by migrate_format_1 (section 1); 2 is refused
```

---

## 3. Thesis-§2 term ↔ record field (1:1)

| Thesis §2 term | Record field |
|---|---|
| Target-system contract (NeuralOp core types: geometries, counts, capabilities) | `identity.platform` (resolved `cores[]`, `weight_bits`, capability bits — verbatim) |
| Firing regimes / promised core semantics | `identity.cell_key` + `identity.mode` |
| ComputeOps (host ops for what cannot lower to MVMs) | `schedule.stages[*]: ComputeOpRecord` |
| Deployment IS a schedule (ordered passes over the alternating structure) | `schedule.stages` (program order) + `schedule.pass_count` |
| A pass | `SegmentRecord` (one per `(segment_index, pass_index)`) |
| Pass from blocking non-MVM interleave | segment boundaries between `ComputeOpRecord` stages |
| Pass from capacity overflow | `SegmentRecord.pass_reason == "capacity_overflow"` |
| Reprogram vs reuse core-resident weights | `SegmentRecord.programming` + `schedule.reprogram_passes`/`reuse_passes` |
| Parameters sent to the chip | `SegmentRecord.params_programmed` (count) + `params_bytes` (bytes) |
| Connectivity sent to the chip | `SegmentRecord.connectivity_entries` (count) + modeled bytes (cost model, banded) |
| Banded reuse-vs-reprogram cost | cost-model terms carrying `Band` over the fields above |
| Segment's cores | `SegmentRecord.cores` |
| Segment latencies | `static_latency_levels` (static) + `per_segment[*].timesteps_executed / sim_time_s` (measured) |
| Spans (connectivity structure) | `SegmentCoreRecord.connectivity_entries` |
| Mapping/placement (softcore→hardcore, banks) | `placement.softcores`, `placement.banks` |
| Tiles (NoC-free hard-core groups) | `placement.tiles` + `placement.floorplan` |
| Accelerator area: core counts and occupancy | `utilization.crossbar` + `utilization.layout` |
| Spike traffic per boundary | `traffic.boundaries` |
| Spike traffic per tile / NoC hop | `traffic.noc` |
| Energy | `energy` (measured breakdown) + modeled terms (cost model) |
| End-to-end latency decomposition | `timing.latency` |
| Throughput | cost-model output `throughput(record)` (samples/s from the decomposition) |
| Deployed accuracy ("read from the chip") | `accuracy.deployed` + `accuracy.reads` |
| Certified accuracy | `accuracy.certificates` (FATAL gates; the two static program check records beside them) |
| Deployment options (mapping strategy, tolerances → attainable quantization) | `identity.deployment_options` |
| Workload × topology | `identity.workload`, `identity.model_type/model_name/config_digest` |

---

## 4. Producer wiring (fragment → producing step → carry → today's producer)

Carry mechanism: pipeline-cache entries (`add_entry` / step `PROMISES`), JSON-safe dicts
re-typed on read — resume-safe, inspectable, and exactly how `ir_graph` /
`hard_core_mapping` already travel between steps.

| Fragment (cache key) | Producing step | Today's producer — status |
|---|---|---|
| identity | Deployment Record (assembly) | `DeploymentPlan.resolve`; `build_platform_constraints_resolved` — live |
| `deployment_record_scm` (reuse plan, relay count, IR latency) | Soft Core Mapping | `weight_reuse_plan_from_graph` (`mapping/weight_reuse.py:140`) — print-only, gated; relay count (`depth_balancing.py:255`) — printed+dropped; `IRLatency` — print-only |
| `deployment_record_hcm` (schedule, placement, utilization, programming, boundary traffic, hcm/value reads, certificates) | Hard Core Mapping | stage/pass census — print; `weight_programming_report` (`weight_programming.py:42`) — print+event; `CrossbarUtilizationReport` — write-only json; `LayoutVerificationStats` — GUI snapshot only; placements (`hard_core_mapping.py:174-206`) — never serialized; `flow_node_counts` (`count_alignment.py:160`) — collapsed to 3 certificate scalars |
| `deployment_record_nevresim` (probe read, total spikes, host-op walls) | nevresim Simulation | probe accuracy — live; `total_spikes` (`nevresim_driver.py:85-87`) — printed+dropped |
| `sanafe_simulation_results` (per-segment timing/energy/NoC/tiles, floorplan) | SANA-FE Simulation | `SanafeStepReport` — exists (only 6 scalars reach `CostRecord` today) |
| host-op wall times | inside simulator runs | NEW: opt-in `StageTimer` wrapping the `on_compute` invocation in `run_hybrid_stages` (default None ⇒ byte-identical) |
| `ft_pass_walls.json` | tuner-hosting adaptation steps | producer shape exists (`ft_pass_wall_metrics()` — zero callers); reader already waits (`cost_extraction.py:314`) |
| sealed record + `deployment_record.json` + projected `cost_record.json` | **Deployment Record (NEW terminal step)** | legacy emission `SanafeSimulationStep._emit_cost_record` — moves here |

## 5. Required-fragment availability matrix (seal-enforced, plan-derived)

| Condition on the resolved plan | Required fragments |
|---|---|
| always | identity, schedule, placement, utilization, accuracy, timing (static part) |
| counts-observable mode ∧ spike-count gate armed | `traffic.boundaries` |
| `enable_sanafe_simulation` | `energy`, `timing.per_segment`, `traffic.noc`, `placement.floorplan` |
| nevresim applies | a `"nevresim"` read in `accuracy.reads` |
| a tuner-hosting adaptation step in the resolved step list | `adaptation` |
| `event_census_samples` > 0 (the Event Census step) | `energy.synaptic_events` |

Seal cross-checks (the three formerly-disconnected surfaces must agree):
`schedule.pass_count == utilization.layout.schedule_pass_count`;
`Σ SegmentRecord.params_programmed == weight_programming_report.params_programmed`;
`utilization.crossbar.cores_allocated == Σ len(segment.cores)`; every attached group has a
provenance entry. Double-attach raises; missing-required raises. No `best_effort`.

## 6. Continuity contract — legacy `cost_record.json`

- Written by the new terminal step as a **projection** of the record, same directory, same
  sanafe-conditional as today (no SANA-FE ⇒ no `cost_record.json`).
- Live fields (`cell_key, mode, backend, acc_deploy, mj_per_sample, spikes, latency_steps,
  cores, s_global, depth, energy_proxy_neuron_steps, provenance.run_dir, format_version=3`)
  are **value-identical** to today's `extract_cost_record` output — pinned by a
  golden-fixture test.
- Formerly-dead fields go live from the record: `reprogram_passes, reuse_passes,
  params_reloaded, max_ft_pass_wall_s, ft_pass_walls`.
- `activation_bytes_moved` stays 0: no producer exists anywhere in the codebase; activation
  movement is modeled via traffic terms instead. (Disposition stated here deliberately.)
- `SanafeSimulationStep._emit_cost_record` and its `best_effort` wrapper are deleted.

## 7. Cost-model coefficient inventory (bands, with bases)

Applied by `deployment_record/cost/` to **real record quantities** (never to module
constants; the VGG16 illustration in `weight_reuse_cost_model.py` stays as-is).

| Coefficient | low / nominal / high | Basis |
|---|---|---|
| `e_dma_per_byte_mj` | 31e-9 / 160e-9 / 320e-9 | HBM2 ~3.9 pJ/bit · DDR3 ~20 pJ/bit (Horowitz 45 nm) · off-chip worst case (existing `DEFAULT_COEFFICIENT_BAND`) |
| `bytes_per_param` | 0.5 / 1.0 / 2.0 | 4-bit · 8-bit · 16-bit weights (existing band) |
| `e_sync_barrier_mj` | 1e-4 / 1e-3 / 1e-2 | ~0.1 / ~1 / ~10 µJ per barrier (existing band) |
| `bytes_per_connectivity_entry` | **4 / 8 / 16** | **NEW — needs owner sign-off.** Span entries are exact counts; their byte size is modeled until a real chip wire format exists (`chip_spans.txt` is a simulator exchange format, not chip DMA truth). |
| `CoreInitCoefficients.energy_mj` (per core) | 8.96e-8 / 1.8637e-5 / 7.4547e-5 | **NEW — needs owner sign-off.** DERIVED at import from the SANA-FE per-event presets: a core init writes every neuron's soma state once, priced as `(soma_access + soma_update)` per neuron × a reference core — TrueNorth over 256 neurons (low), Loihi over 256 (nominal) and 1024 (high). Per-core SIZE uncertainty lives in the band, not in a hidden constant. |
| `CoreInitCoefficients.time_s` (per core) | 5.12e-7 / 2.4832e-6 / 9.9328e-6 | **NEW — needs owner sign-off.** Same derivation on the presets' `soma_access_latency_s + soma_update_latency_s`. |
| `programming_bandwidth_bytes_per_s` | **1e9 / 12.8e9 / 256e9** | **NEW — needs owner sign-off.** Programming-payload DMA bandwidth: ~1 GB/s serial configuration port · DDR3-1600 single channel ~12.8 GB/s · HBM2 stack ~256 GB/s. No chip programming port is measured anywhere in this program. A DIVIDING coefficient: the latency term reads the opposite corner so it stays monotone. |
| `sync_barrier_s` (latency twin of `e_sync_barrier_mj`) | **6.4e-8 / 8.0e-8 / 6.4e-7** | **NEW — needs owner sign-off.** DERIVED from the presets' `tile_hop_latency_s` (TrueNorth 4 ns / Loihi 5 ns) × a 16-hop (8-hop diameter, out and back) to 128-hop mesh traversal. |

Every modeled term ships `(value, band, kind="modeled", basis)`; measured terms ship
`band=None`. Latency decomposition never double-counts NoC (measured `sim_time_s` already
includes it; the record says so in `LatencyDecomposition.note` — the model REFUSES a record
whose note does not state the discipline).

Applied by `DeploymentCostModel` (`deployment_record/cost/model.py`), whose coefficient
fields ARE the table above. Two application rules are structural: `bytes_per_param` is
inventory-only — the record's `params_bytes` is already a byte count
(`build/payload_sizes.py`), so the payload goes through the model's per-BYTE DMA channel and
the weight width is never applied twice; and a **resident** segment costs exactly the per-core
reset constant (zero payload — nothing is reprogrammed into its cores).

## 8. Objectives registry v2 (consumer summary)

`ObjectiveSpecV2{key, direction, unit, provenance, availability, extractor}` over a
`RecordView` (full record | candidate static view). The legacy 8 re-register byte-equal
(`estimated_accuracy, total_params, total_param_capacity, total_sync_barriers,
param_utilization_pct, neuron_wastage_pct, axon_wastage_pct, fragmentation_pct`); added:
`deployed_accuracy, mj_per_sample, latency_steps, host_op_wall_s, total_spikes, pass_count,
reprogram_passes, reprogramming_bytes, params_reloaded, noc_inter_tile_packets,
noc_total_packets, programming_energy_mj, sync_barrier_energy_mj, throughput_samples_per_s`.
Duplicate registration raises — new objectives are additions, never surgeries. Unknown or
unavailable objective names fail loud (replacing today's silent drop).

**As implemented (stage 6, `deployment_record/objectives/`).** The spec carries one further
declared field, `requires` — the datum an axis needs, stated once next to its availability
predicate — so an unavailable objective can SAY what it is missing (the loud resolution error
and the wizard's `unavailable_reason` are the same string; no per-objective special cases).
Availability and extraction are one reader (`Backing`), so an axis can never advertise itself
and then fail to produce a number. `for_search_mode(mode)` asks availability of a *candidate
capability probe* — a maximally populated `CandidateStaticView` whose accuracy estimate exists
only where the mode trains — so hardware-only search drops `estimated_accuracy` because a
hardware candidate carries no accuracy read, not because a list says so. The resulting search
catalog is the legacy 8, byte-equal in keys/directions/ORDER, and `search/results.py` is its
projection. Two dispositions worth stating: `pass_count` is keyed to the SEALED schedule census
even though the static layout stats also carry `schedule_pass_count` (lifting a static pass axis
into the search catalog changes every optimizer's objective vector — a search-surface decision,
W5.1); and `total_sync_barriers`/`total_params`/`estimated_accuracy` are candidate-side axes with
no record twin (the record carries no host-slot census, no torch parameter census, and no
search-time proxy — `deployed_accuracy` is its measured counterpart).

## 8b. Introspection channel (as implemented, W5.2, `deployment_record/introspection/`)

The same registry idea, one level up from scalars: seven typed payloads
(`softcores, layer_rollup, bank_composition, placement, schedule, capabilities,
layout_stats`) over the SAME two completenesses — `CandidateLayoutView` (a search
candidate's shape-only layout) and `RecordIntrospectionView` (a sealed record). Each
payload carries its own `payload`/`payload_version` and refuses to load under another
name or version; a payload is served exactly when its backing datum is populated, and
serving an unavailable one raises naming what it requires (`placement` needs a sealed
record; `softcores` is the candidate's own table, whose sealed counterpart IS
`placement`). Three enabling repairs landed with it:

1. `LayoutSoftCoreSpec` carries `bank_id` + `perceptron_index` — the mapper's own
   side-tables, which previously died at the `collect_layout_softcores` boundary. Layer
   rollups now key on `perceptron_index`; the core NAME is a label, never a key (the
   name-splitting heuristic is deleted).
2. `ChipCapabilities.capability_bits()` serves the COMPLETE declaration (derived from
   the dataclass) and `layout_kwargs()` the subset the layout helpers take — the
   permission bits PLUS `max_schedule_passes`. `from_platform_constraints`
   resolves the core geometry too (`max_axons`/`max_neurons` as the EFFECTIVE per-core
   limits, `hardware_bias`) through `resolve_platform_mapping_params`, the same SSOT the
   layout mapper is configured from — a served bit is the platform's answer, and a `null`
   means "this platform declares no core grid", never "nobody looked".
   **Behaviour change (BANK-CLUSTERED ONLY):** on a `bank_clustered` platform the
   searched/previewed pass structure is now the one `build_hybrid_hard_core_mapping`
   composes, not the capacity-split pool one — on BOTH layout entry points
   (`compute_mapping_stats` for a search candidate, `verify_hardware_config` for the GUI
   verify route, the wizard mini-view and every capacity gate). The bank-clustered
   ALLOCATION is a single shared law (`mapping/support/schedule/bank_clustered_law.py`)
   both sides call. Where the policy does not apply — a `pool` platform, an owned-weight
   core, an intra-segment dependency, an unpackable or per-ordinal-unstable composition —
   the previous answer stands byte-identically, INCLUDING the pool gap in §9.4.
3. Optimizers depend on the introspection types only. The compilagent backend imports
   nothing from `mapping` (AST-pinned) and derives one read-only tool per
   candidate-answerable payload from the registry, so a registered payload reaches the
   agent without hand-written plumbing. What it PERSISTS (`introspection.json`) is wrapped
   by `channel_envelope`, stamping `INTROSPECTION_FORMAT_VERSION` (the envelope
   convention) around payloads that each carry their own `payload_version`. The view it
   serves is built by `CandidateLayoutView.packed` from the SEARCH PROBLEM's own
   `candidate_layout(configuration)` census (spec W5.1) — the backend reaches into no
   private member and re-packs nothing, so the agent's payloads and the search's scores
   are two projections of ONE layout rather than two computations of it.

Stated dispositions:

- A candidate's `schedule` payload reports the deployed TOTALS (passes, barriers) and a
  per-segment core census, but not a per-segment pass split — the layout answer computes
  the split internally and publishes the totals; re-deriving it per query would double the
  packing work on the candidate hot path.
- The shape-only twin of the bank-clustered law sizes instances from the layout spec,
  which is recorded BEFORE elimination, while the builder sizes them post-compaction
  (`compacted_core_extent`). The shape-only extent is therefore ≥ the deployed one, so
  this side can only DECLINE a segment the builder would have composed — it can never
  claim residency the hardware cannot hold.

## 9. Known limitations (stated, not hidden)

1. **nevresim cycle counts do not exist** — the C++ span machinery is connectivity
   compression, not a timer. v1 ships the nevresim fragment without cycles and the timing
   provenance says so; extraction is a follow-up requiring a vendored-C++ export.
2. **Boundary traffic is reduced at the gate** (per-node totals/maxima), never raw `(B, n)`
   tensors — bounded artifact size by construction.
3. **Resume DAG**: old run dirs lack the new fragment entries, so resumes of pre-record runs
   re-run from an earlier step than before. Accepted and documented.
4. **The POOL search/deploy divergence is CLOSED** [C4]. W5.2 closed the
   `bank_clustered` half; the pool half stayed open because the layout answer, when the
   FLAT pack already fits, short-circuited to the unscheduled census and reported
   `schedule_pass_count = 0` while the builder emitted one pass per neural segment
   (measured: searched 0 vs deployed 6 on a roomy 6-segment pool). The rule is now
   general — with `allow_scheduling` on, the deployment builds a scheduled program, so
   the searched census is the SCHEDULED one whatever the policy; the policy decides
   WHICH schedule is composed (bank-clustered residency, else the capacity split),
   never whether one exists. Two second-order facts came with it: the pass-count
   agreement is the structural equality the fidelity contract (C4) gates on, and the
   scheduled census describes ONE PASS's occupancy rather than the flat pack's, which
   is the same semantics `bank_clustered` already had. `allow_scheduling` off still
   reports the flat pack, because then the builder runs no schedule at all. Pinned by
   `tests/unit/mapping/test_schedule_pool_residual_gap.py`, which now asserts the
   agreement it used to measure as a gap.
5. Record emission is fail-loud; a run whose record cannot seal fails. This is the intended
   discipline (acceptance: every tier run emits a schema-valid record).

## 10. Owner sign-off checklist

- [ ] Fragment field lists (§2) — complete and correctly typed for the thesis defense story
- [ ] Thesis-term ↔ field table (§3) — 1:1, no term unrepresented
- [ ] Producer wiring (§4) — agreed carry mechanism and step ownership
- [ ] Availability matrix + seal cross-checks (§5)
- [ ] Continuity contract (§6) — incl. `activation_bytes_moved` staying 0 and the emission
      moving to the terminal step
- [ ] `bytes_per_connectivity_entry` band 4/8/16 B (§7) — bless or amend
- [ ] Objectives catalog additions (§8)
- [ ] Known limitations (§9) — acceptable as stated
