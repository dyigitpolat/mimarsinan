# Multi-Pass Execution at Equal Chip Area

## What the Paper Reports

Section VI-B asks whether multi-pass execution fits a more accurate network on the same chip area.
Table V gives the costs and gains of five designs, Fig. 11 the fronts and the five-seed gains, and the abstract, the introduction and the conclusion repeat the ratios of the main pair.
The main pair is full-width ResNet-18 in passes against the filling ResNet-10, the most accurate of our networks whose weights the 242 cores hold at once.
Supplement Section S28 gives the setup, Table S14 the constants of the chip and Table S15 the networks whose weights the cores hold at once.
The gains on the test images come from the third evaluation (`artifact/experiments/test_read`).
The DRAM interface and the pass barrier have a folder of their own (`artifact/experiments/dram_interface_and_barrier`).

## Setup

- **Toolchain.** Revision 0ed6a390 for the prices and the deployments, with one difference: the search for the filling networks ran on an earlier revision, and revision 0ed6a390 priced its plans again.
- **Chip.** The COMPASS-geometry study: 242 digital in-memory cores of 256 inputs by 64 neurons with 4-bit weights, a buffer of 40 KB and a write port of 0.34 ns per byte. `records/revision/cost_analyses/out/item3/chips_table.json` gives its constants with their sources, except for the buffer: its entry names 32 KB, 2.5 pJ per byte and 0.137 mm2 per core, the values before the pipelined schedule was chosen.
- **Buffer.** All prices of the comparison use 40 KB, 2.77 pJ per byte and 0.138 mm2 per core. The energy per byte is interpolated log-log over the capacity between two published 45 nm SRAMs, 2.5 pJ at 32 KB and 12.5 pJ at 1 MB (Jouppi et al., ISCA 2021, Table 2): 2.5 x 5^(ln(40/32)/ln(32)) = 2.77 pJ. `scripts/pipelined_baseline/price40.py` prices with this rule, which `scripts/pipelined_baseline/klib.py` holds (function `buf_e45`).
- **Single-load side.** Thirteen networks whose weights the 242 cores hold at once: the networks of the pool that fit and eight that we shaped to fill the cores. `PROTOCOL.md` of the filling networks states the rule, which we wrote before the first training run.
- **Multi-pass side.** The 48 networks of the pool (`artifact/experiments/equal_budget_scenarios`).
- **Training.** The recipe of the pool, five seeds, with a teacher and as a control without it. Both sides come from runs in one software environment.
- **Schedules.** Layer replication, pass sharing, the pass order and, for the single-load designs, the batch pipeline with 16 inputs. Both sides use the buffer and the same number of evaluations in the search.
- **Costs.** The estimate of the toolchain with the work and the link of a Jetson-class host and one DRAM device. The idle energy of the host is stored apart.

## How It Was Run

1. `scripts/filling_networks/` finds the candidate networks (`stage_enum.py`, `fit_scan.py`, `widths.py`), trains them (`run_one.py`, `run_pool.py`) and selects the filling network by the development split (`analyze.py`, `make_results.py`).
2. `scripts/plan_search/` searches replication, pass sharing and pass order for each network and batch. The toolchain prices every plan that enters a table or a front (`price_plans.py`).
3. `scripts/without_teacher/run_one.py` repeats the quantized training without the teacher.
4. `scripts/deployments/` builds twenty deployments, four networks at five seeds, compares each program with its plan and its outputs with the network without core limits, and collects them (`collect_all.py`).
5. `scripts/pipelined_baseline/` searches and prices the schedules with the batch pipeline (`plans40.py`, `price40.py`, `fronts40.py`), builds eight pipelined and single-load deployments (`row.py`, `chip_order.py`), and draws the random errors of the constants (`draws40.py`).
6. `scripts/further_analyses/` computes the values kept in the DRAM (`item1.py`), the draws within one chip (`item4b.py`) and the scenario counts with the eight added networks (`item9.py`, `item9b.py`).

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/equal_area/out/price/k137.json` | the pricing record of full-width ResNet-18 in Table V at batch 64, with its buffer and its area | `text_gain_buffer`, `text_ea_chip`, `text_samechip_8`, `text_samechip_10` |
| `records/revision/equal_area/out/table6.json` | the designs of Table V at batches 64, 16 and 1 with all cost terms, their ratios, the larger chip and the limit of the write port | `samecores`, `samefullpassesonly`, `samefullwrites`, `text_abstract_area`, `gaintime`, `gainenergy`, `text_study_write`, `samearea` and 62 more |
| `records/revision/equal_area/out/FRONTS.json` | the fronts of both sides for each batch, count of DRAM devices and schedule rule, and on generic 22 nm | `text_ea_fastest`, `text_ea_generic_best` |
| `records/revision/equal_area/out/intervals.json` | the cost intervals in which each side is more accurate | `matchedone`, `text_matched_interval`, `matchedfull`, `matchedsmall`, `matchedtime`, `text_ea_pipeline_multi`, `text_ea_nearest_energy` |
| `records/revision/equal_area/out/draws.json` | time and energy ratios under random errors of the constants | `drawstime`, `drawsenergy`, `drawsfaster`, `text_ea_draws`, `text_ea_draws_count`, `text_ea_draws_apart`, `text_ea_draws_16` |
| `records/revision/equal_area/out/pipebase.json` | the eight deployments of the pipelined and the single-load designs with their verdicts | `text_ea_outputs` |
| `records/revision/equal_area/out/fig_samearea.json` | the data of Fig. 11 before the gains of the third evaluation were added | none |
| `records/revision/equal_area/PROTOCOL.md` | the protocol of the pipelined deployments, written before their runs | none |
| `records/revision/equal_area_deployments/out/b3.json` | the twenty deployments of four networks at five seeds with their verdicts, outputs and counts | `text_ea_outputs` |
| `records/revision/equal_area_deployments/PROTOCOL.md` | their protocol, written before the runs | none |
| `records/revision/filling_networks/results.json` | the candidate networks, the selection, the five-seed counts and the repeated trainings | `text_filling_channels`, `text_filling_cores`, `text_ea_empty_cores`, `text_ea_rerun`, `text_ea_rerun_count`, `text_ea_nearest`, `text_fill_r10_s128_224_256_256`, `text_fill_r18_s64_128_128_256` and 7 more |
| `records/revision/filling_networks/PROTOCOL.md` | the rule for the candidates and the selection, written before the first training run | none |
| `records/revision/filling_networks/AMENDMENT1.md` | the amendment on repeated trainings | none |
| `records/revision/filling_networks/AMENDMENT2.md` | the amendment on the fronts | none |
| `records/revision/training_without_teacher/results.json` | the counts of the networks trained without the teacher | none |
| `records/revision/training_without_teacher/PROTOCOL.md` | the protocol of these trainings | none |
| `records/revision/cost_analyses/out/item1.json` | the kept values and the parts of time and energy of each design | `sametwokept`, `samefullkept` |
| `records/revision/cost_analyses/out/item4b.json` | draws in which the best design of a chip changes | `text_ea_draws_best` |
| `records/revision/cost_analyses/out/item3/chips_table.json` | the constants of the chip descriptions and of this chip | `dsechipnames`, `text_generic_write`, `text_chip_sram_cim_macro`, `text_chip_neurram`, `text_chip_hermes_64`, `text_chip_generic_estimated_22nm`, `text_chip_isaac_like`, `text_chip_study_compass` and 15 more |
| `records/revision/cost_analyses/out/area_parts.json` | the parts of the area estimate | `text_samechip_10` |
| `records/revision/figure_data/gains_test.json` | the per-seed counts that Fig. 11(c) draws | none |

## How to Read the Records

- `table6.json`: `table6/<batch>/<design>` holds one design. The designs are `half` (ResNet-18 at half width), `fill` (the filling ResNet-10), `x07` (width 1/sqrt2), `x1` (full width) and `big` (full width on 740 cores). `ratios/<batch>/<design>` divides by the filling ResNet-10.
- `time_us` and `energy_uJ` are the nominal values, and `time_band` and `energy_band` the values at the low, nominal and high constants.
- `pipebase.json` and `b3.json`: `deployments` has one entry per network and seed. `conditions` lists what each deployment had to meet, and `outputs/differ` counts differing outputs.
- `results.json` of the filling networks: `seed0` lists the nine candidates of Table S15 with their development counts of 5,000 images, and `five_seeds` the counts at seeds 1 to 5.
- The protocols name a table as Table VI that is Table V in the paper.

## Not Included

The trained checkpoints, the built programs and the per-image outputs are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
