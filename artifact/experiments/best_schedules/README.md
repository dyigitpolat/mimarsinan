# Best Schedules with and without Barrier Elimination

## What the Paper Reports

Section VI-B asks for the best design of full-width ResNet-18 under each cost metric.
Table IV gives the best designs on 242 and on 740 cores, Fig. 11(a) the time as techniques are added, and Fig. 11(b) the gain against the time of one barrier.
The abstract, the introduction and the conclusion repeat the gain of 1.3 to 1.9 times at the barrier times of Loihi.
Supplement Section S32 describes the baseline and the search. Tables S20 to S25 give the results by technique, metric, core count, barrier time and buffer size, Table S26 the planners on the chips of COMPASS, and Tables S27 and S28 the orders of chip and network design.
All values are estimates. The built and verified deployments of schedules with barrier elimination are in `artifact/experiments/built_networks`.

## Setup

- **Toolchain.** Revision 277753bd for the schedules with concurrent writes, and revision 4f90ac02 for the schedules without them. The first study of the barrier time ran on revision 0ed6a390.
- **Working names.** The records and scripts call concurrent writes `overlap`, and they call barrier elimination `shared barriers`. `S1` is the schedule with a barrier after every pass, and `S2` the one with a barrier after every sample. The baseline is the better one of the two. The records name it `published`, `the reference` or `PUB`.
- **Chip.** Cores of 256 inputs by 64 neurons with 4-bit weights, a buffer of 40 KB, one write port of 0.34 ns per byte, one DDR4 device where weights or values leave the chip, and a barrier of 465 ns. The number of cores is free from 19 to 740.
- **Baseline.** Layer copies, every partition of the network into loads, a layer pipeline, up to 16 overlapping inputs, one load per batch and concurrent writes. We did not build its plans, and with concurrent writes its values are estimates outside the toolchain that favor the baseline.
- **Our schedules.** The same techniques with barrier elimination and with layers that stay on the chip. Their values are prices of the toolchain.
- **Metrics.** Time, energy, their product, and the product of area and time, at batches 64 and 1.
- **Protocol.** We fixed the metrics, the baselines and the test of convergence before the runs. Twelve amendments followed. Two of them widened the baseline (Amendments 2 and 7), and later ones widened the search and added barrier times and buffer sizes (Amendments 9 to 12).

## How It Was Run

1. `scripts/extract2.py` and `scripts/fillstruct.py` read the layers of a network on a given number of cores. `scripts/eng.py` counts passes, barriers, waiting values and transfers.
2. `scripts/srch.py` searches the copies and partitions without concurrent writes. `scripts/select2.py` and `scripts/pick2.py` choose the best plans of both sides, with the genetic search of COMPASS among the baselines. `scripts/deep.py` searches the layers that stay on the chip.
3. `scripts/over.py`, `scripts/ov.py` and `scripts/ovdeep.py` do the same with concurrent writes. `scripts/s2same.py` and `scripts/s2cand.py` compute a barrier after every sample.
4. `scripts/plib.py`, `scripts/pp.py` and `scripts/pp14.py` price plans with the toolchain.
5. `scripts/steps_both.py` writes the steps of Fig. 11(a), `scripts/barrier_dense.py` the 14 barrier times of Fig. 11(b), `scripts/cross14.py` the curves with their slope test, and `scripts/buffer_join.py` the buffer sizes.
6. `scripts/planners_on_compass_chips/` compares the planners on the chips of COMPASS, and `scripts/network_and_chip/` compares the orders of chip and network design.
7. `scripts/ovfinal.py` and `scripts/final2.py` join all parts in `results.json` and `figdata.json`.
8. `scripts/test_eng.py`, `scripts/test_over.py`, `scripts/test_stat.py` and `scripts/closed_error.py` compare our counts with the toolchain, and `scripts/anneal.py` and `scripts/rulecheck.py` test the convergence of the search. `annealing.json` and `core_counts.json` collect values from the logs and the search records.
9. `scripts/barrier_elimination/` holds the earlier search with barrier elimination and without concurrent writes for the designs of the equal-area comparison, `scripts/concurrent_writes/` the same with concurrent writes, and `scripts/barrier_time/` the first study of the barrier time.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/refinement/best_schedules/results.json` | every result with and without concurrent writes: best designs per metric and core count, steps, barrier times, planners, and network and chip together (Table IV, Tables S20 to S28) | `bdgaintime`, `bdtime`, `bdlayertime`, `bdpubtime`, `bdlayerenergy`, `bdpubenergy`, `bdenergy`, `bdgainenergy` and 171 more |
| `records/refinement/best_schedules/steps_both.json` | the time and energy as techniques are added, for both places of the barrier (Fig. 11(a), Table S20) | `text_sch_step_one_copy`, `text_sch_step_copies`, `text_sch_step_pipeline`, `text_sch_step_inputs`, `text_sch_step_overlap`, `text_sch_step_ours`, `text_sch_step_halves`, `text_sch_step_half_energy` |
| `records/refinement/best_schedules/barrier_dense.json` | time and gain at 14 barrier times on 242 and 740 cores (Fig. 11(b), Table S23) | `bdgainshort`, `text_main_barrier_range`, `text_sch_gain_range`, `text_sch_gain_ends`, `text_sch_barrier_sweep`, `text_sch_barrier_0`, `text_sch_barrier_10`, `text_sch_barrier_30` and 20 more |
| `records/refinement/best_schedules/buffer_sweep.json` | time and gain for buffers of 40 to 1,024 KB (Table S25) | `text_main_chip`, `bdbufgain`, `bdbufend`, `text_main_buffer`, `text_sch_gain_ends`, `text_sch_buffer_113_40`, `text_sch_buffer_113_64`, `text_sch_buffer_113_128` and 16 more |
| `records/refinement/best_schedules/out/p14/curves.json` | the best value of each side at each barrier time, with and without concurrent writes, and the slope test (Table S24) | `text_sch_slope_test` |
| `records/refinement/best_schedules/figdata.json` | the results arranged for figures | none |
| `records/refinement/best_schedules/core_counts.json` | the core counts that the comparison of design rules with co-design tried for each network (Table S27) | `text_design_core_counts` |
| `records/refinement/best_schedules/annealing.json` | the test of the search by simulated annealing, one entry per load of a plan | `text_annealing_allotments` |
| `records/refinement/best_schedules/PROTOCOL.md` | the protocol, written before the runs of record | none |
| `records/refinement/best_schedules/AMENDMENTS.md` | its twelve amendments | none |
| `records/refinement/barrier_elimination/table.json` | the designs of the equal-area comparison with barrier elimination and without concurrent writes at batches 1 to 256 | `text_nw_opening_limits`, `text_nw_limits`, `text_big_cores` |
| `records/refinement/barrier_elimination/breakdown.json` | their time and energy split into barriers, weight writes and other work | `text_buffer_ratios` |
| `records/refinement/barrier_elimination/breakdown_64KB.json` | the same with a buffer of 64 KB | `text_buffer_ratios` |
| `records/refinement/barrier_elimination/breakdown_128KB.json` | the same with a buffer of 128 KB | `text_buffer_ratios` |
| `records/refinement/barrier_elimination/values.json` | the values of these designs beside those of version 2 of the paper | none |
| `records/refinement/barrier_elimination/fronts.json` | the fronts of accuracy against time and energy at seed 0 | none |
| `records/refinement/barrier_elimination/map.json` | the ratios of these designs over the barrier time and the write time | none |
| `records/refinement/barrier_elimination/cores.json` | the designs on fewer cores, and full-width ResNet-18 on 740 cores | none |
| `records/refinement/barrier_elimination/draws.json` | the ratios under random errors of the estimate | none |
| `records/refinement/barrier_elimination/clock.json` | the ratios over the clock, and the energies with other values per multiply-accumulate | `text_nw_overlap_bytes`, `text_robust_write`, `text_mac_scaled` |
| `records/refinement/concurrent_writes/table.json` | the same designs with concurrent writes at batches 1 to 256, each by one rule of choice | `text_sch_second_planner`, `text_big_single` |
| `records/refinement/barrier_time/map.json` | the first study: the ratios over the barrier time and the write time with one barrier after every pass | `text_sch_gain_range`, `text_sch_barrier_loihi`, `text_sch_barrier_range` |
| `records/refinement/barrier_time/breakdown.json` | the time and energy of these designs split into barriers, weight writes and other work | `text_samechip_11` |

## How to Read the Records

- `with_overlap/part1/batch <K>|<metric>|<cores>` in `results.json` holds the best design of a metric: `ours`, and in `rows` the baselines `S1` and `S2`, each also with a greedy partition and with one copy per kernel. `t` is the time in us, `e` the energy in uJ, `N` the cores, `B` the overlapping inputs, `D` the products of a core between two barriers and `stay` the layers that stay on the chip. `priced` is true if the toolchain priced the plan.
- `edp` is energy times time, and `adp` area times time. `time` takes the least energy among the plans within 0.5% of the least time, and `strict` takes the least time itself, which Table IV prints.
- `with_overlap/part1/batch <K>|curve` gives the values per core count (Table S22).
- `with_overlap/part2` holds the chips of COMPASS, `M` with 256 and `L` with 576 arrays, in inferences per second. `part3` compares co-design with the design rules for each accuracy target.
- `points` in `barrier_dense.json` and `buffer_sweep.json` give the time with a barrier after every pass, with a barrier after every sample and of our schedule. A field with `our_rule_for_writes` belongs to the variant in which the baseline writes a core only while this core computes nothing.
- `designs` in the tables of the equal-area comparison: `half` is ResNet-18 at half width, `near` ResNet-18 with 64, 128, 128 and 256 channels, `fill` the 3.5M ResNet-10, `x07` ResNet-18 at width 1/sqrt2, `x1` full width, and `big` full width on 740 cores. The records call a design with reloading `multi-pass`.
- The paper and the supplement do not print the values of `barrier_time/`. They print newer values with barrier elimination.

## Not Included

The lists of plans, the price files of single plans and the logs of the searches are not published. The scripts are published without comments, and the small C programs that some of them load are not part of this copy. A script that held settings of our machines is not published. The authors can be asked for them.
