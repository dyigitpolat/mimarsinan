# Comparison with the Simulator of CIMFlow

## What the Paper Reports

Section V-E (Published chips) and Fig. 9(b) compare our estimate with the simulator of CIMFlow at twelve points.
Supplement Section S24 splits the difference: the bytes of the weight load, the latency with equal bytes and the share of static power.
Supplement Section S23 gives the share of the weight load in our latency if the weights pass a configuration port.

## Setup

Fields are named by their path inside the record, as in `artifact/numbers/index.json`.

- **Toolchain.** Revision 4525d405, named in each run record by its digest, beginning `644b4c3bc5d7`, in `head`,
  and by the revision it was made on, e5f6bb37, in `base_commit`. `artifact/VERSIONS.md` gives these revisions in the toolchain
  repository.
- **Networks and pairings.** ResNet-18 and ResNet-50, each on two crossbar pairings, `cimflow` and `cimflow512`
  (`file` of `tc_points.tsv`).
- **Budgets and batches.** 9 and 36 cores for the `cimflow` pairing and 144 and 576 for the `cimflow512` pairing
  (`budget` of `tc_points.tsv`), at the batch sizes of the field `K`.
- **Arguments.** The full argument list of each run, among them the core geometry, the weight and input bits and the
  chip description, is kept in `argv` of each run record and in the first line of each run's output.
- **Decomposition.** `decompose.json` compares our plans of ResNet-18 and ResNet-50 with the simulator at the twelve points, with the weight store modeled as the on-chip memory of CIMFlow.

## How It Was Run

Our estimator ran once per network and pairing at these budgets and batch sizes, on revision 4525d405, and wrote one
line per point to the run's output and one run record. A second pass collected every point into `tc_points.tsv`,
with the weight load's time, the estimated latency and their ratio. The estimator script and its driver are not
published, since they are kept with comparison data that stays out of the public copy.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/runs/cimflow_resnet18_nonblind.jsonl` | the estimate per point, ResNet-18 on the `cimflow` pairing | `latloadshare`, `latloadpoints`, `latloadcores` |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/runs/cimflow_resnet50_nonblind.jsonl` | the same for ResNet-50 | `latloadshare`, `latloadpoints`, `latloadcores` |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/runs/cimflow512_resnet18_nonblind.jsonl` | ResNet-18 on the `cimflow512` pairing | `latloadshare`, `latloadpoints`, `latloadcores` |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/runs/cimflow512_resnet50_nonblind.jsonl` | ResNet-50 on the `cimflow512` pairing | `latloadshare`, `latloadpoints`, `latloadcores` |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/tc_points.tsv` | one line per point: passes, bytes, compute and load times, load share | none |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/run_cimflow_resnet18_nonblind.json` | the run record of ResNet-18 on the `cimflow` pairing | none |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/run_cimflow_resnet50_nonblind.json` | the run record of ResNet-50 on the `cimflow` pairing | none |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/run_cimflow512_resnet18_nonblind.json` | the run record of ResNet-18 on the `cimflow512` pairing | none |
| `records/frozen/latency_diag_t1_20261123T125524/tiers/fidelity/latency_diag/record_644b4c3bc5d7/run_cimflow512_resnet50_nonblind.json` | the run record of ResNet-50 on the `cimflow512` pairing | none |
| `records/revision/estimate_checks/cimflow/decompose.json` | the twelve points: latency, energy, static energy and weight bytes of both tools | `simlatencyall`, `simmdenergyall`, `simbyteratio`, `simonecopy`, `text_cimflow_bytes`, `simstaticshare` |
| `records/figures_v3/data/fig_compare.json` | the points of the comparison | `text_main_fewest_cores`, `simmdpoints` |

## How to Read the Records

In `tc_points.tsv`, `prog_nom_s` is the weight load's time, `compute_nom_s` the compute time, `L_tc_nom_s` the
estimated latency and `prog_share` the load's share of it, per point named by `file`, `budget` and `K`. A run record
gives `argv`, `head`, `base_commit`, `rc` (the exit code) and `wall_s`.

In `decompose.json`, `ratio_L` and `ratio_E` divide our latency and energy by those of the simulator, `byte_ratio` divides the weight bytes, and `ratio_L_one_copy` is the latency ratio with equal weight bytes.

## Not Included

The estimator script, its driver and the run logs are not in the public copy, since they are kept with comparison
data that stays out of it. CIMFlow is other authors' software, available from its publishers. The authors of this
paper can be asked for the withheld scripts.
