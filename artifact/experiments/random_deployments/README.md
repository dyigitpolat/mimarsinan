# Randomized Tests of Cost-Only Parameters

## What the Paper Reports

Section V-B reports the randomized test of Theorem 1: none of 2,000 accepted random deployments differs from its single-pass plan.
The same section and Supplement Section S26 with Fig. S3 and Table S12 switch off eight conditions one at a time. In 2,908 of 8,000 accepted deployments an output differs, and 351 of them change a classification decision.
The same test on trained networks is in `artifact/experiments/wrong_deployments`.
Section IV-A counts the 50 cost-only parameters of the released toolchain. The test drew from the 45 parameters of revision 0ed6a390. The other five belong to barrier elimination, the order of a batch and concurrent writes, which later revisions added, and this test does not draw them.
Section VII and Supplement Section S26 report analytical TTFS, under which 127 of 1,000 random deployments differ.
Supplement Section S12 reports the drawn deployments that end without a stated reason, and Section S26 the violated conditions of Proposition 2 and the conditions that only a separate simulator switches off.
What the static verification finds on these deployments is in `artifact/experiments/static_verification`.

## Setup

- **Toolchain.** Revision 0ed6a390. The test is part of the toolchain (`scripts/random_deployments.py` and `src/mimarsinan/certification/randomized/`).
- **Programs.** Random networks drawn by the generator of the toolchain, without a trained network or a dataset. The field `coverage` of `report.json` lists what was drawn.
- **Arms.** The arms `on` and `on_scheduled` keep every condition, and `hypothesis_on` counts their deployments together. The arms that begin with `only/` switch off one condition for the semantics that need it, and for R1, R2 and R6 also the relay cores, which hide the defect.
- **Separate simulator.** Conditions that the code cannot switch off are switched off in a simulator that does not share code with the toolchain (`scripts/x3a_golden/` of the toolchain).
- **Older parts.** The count of drawn parameters and the runs of the separate simulator come from revision 4525d405.

## How It Was Run

1. `scripts/random_deployments.py single` of the toolchain switched off one condition at a time until 1,000 deployments were accepted per condition.
2. `scripts/random_deployments.py screen` ran every other arm with the same target, and `scripts/random_deployments.py report` wrote `report.json`.
3. `scripts/cost_only_live.py` of this folder reads the registry of declared parameters and wrote `registry_0ed6a390.json` and the older `live.json`.
4. The shell script that called these commands is not published, because it holds settings of our machines.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/random_tests/screen/report.json` | the report of the randomized test: arms, coverage, outcomes and bounds | `screenaccepted`, `screenbound`, `text_analytical_ttfs`, `assumptionaviolated`, `hypsimonly`, `proptwostreamed`, `proptwowindowed`, `text_ttfs_later_test` |
| `records/revision/random_tests/single/single_conditions.json` | the counts with one condition switched off | `singlecount`, `silentrandom`, `singlediffer`, `singledecisions`, `text_static_accepted`, `text_random_tests_size`, `text_random_tests_caption`, `singlerange` |
| `records/revision/random_tests/registry_0ed6a390.json` | the cost-only parameters of revision 0ed6a390 | `estimaterows` |
| `records/refinement/cost_only_parameters/registry_c1bfcd4e.json` | the 50 cost-only parameters of the released toolchain, revision c1bfcd4e, in the same form | `costonlyrows`, `provenplan`, `provencost` |
| `records/frozen/exactness_block_t1_20261125T031754/exactness_block/644b4c3bc5d7_r3/w12/screen/report.json` | the older report on revision 4525d405, with the runs of the separate simulator | `hypsimrange` |
| `records/frozen/exactness_block_t1_20261125T031754/exactness_block/644b4c3bc5d7_r3/reg/live.json` | the registry of revision 4525d405 | none |
| `records/frozen/exactness_block_t1_20261125T031754/exactness_block/644b4c3bc5d7_r3/w50/summary.jsonl` | an older test of time-multiplexed kernels, one line per program family | none |
| `records/10_wave1/g6_exactness_contract/x3a_golden_runs/screen_1000_100.json` | the runs of the separate simulator | none |

## How to Read the Records

- `single_conditions.json`: `conditions/<condition>` gives the accepted deployments (`accepted`), those that differ (`differ`) and those with a changed decision (`decision_changed`). `controls` runs the differing deployments again with the condition on.
- `report.json`, field `hypothesis_on`: `admitted` counts accepted deployments, `counterexamples` those that differ, `upper_bound_95` is the one-sided 95% bound, `instances` counts all drawn deployments and `outcomes` their classes.
- `arms/boundary_analytical_ttfs` holds the test under analytical TTFS.
- `network_relation/per_semantics/<semantics>` compares the single-pass plan with the network (Proposition 2).
- `registry_0ed6a390.json` and `registry_c1bfcd4e.json`: `cost_only_set_size` is the number of cost-only parameters, `partition_sizes` splits them, and `pricing_only` counts those that only the estimate reads.

## Not Included

The rows per random deployment are not published. The toolchain draws each deployment again from its seed. The authors can be asked for the rows.
