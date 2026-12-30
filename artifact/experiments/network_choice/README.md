# Networks for a Fixed Chip, in a Single Load and with Reloading

## What the Paper Reports

Section VI-C asks which network a chip with 242 cores should run, and whether the chip should hold all weights of this network at once.
Table V gives six networks, and Fig. 11(c) the highest mean accuracy of five seeds within a time.
The abstract, the introduction and the conclusion repeat the main comparison.
Supplement Section S33 gives the design rule, all networks (Tables S31 and S32), the comparison within three time limits (Table S33), the cost at equal accuracy (Table S34), the causes and the sensitivity (Tables S35 to S39), and Figs. S4 and S5.
The gains on the test images (Table S40, Fig. S6) come from the third evaluation (`artifact/experiments/test_read`).
The deployments of the six networks are in `artifact/experiments/built_networks`.

## Setup

- **Toolchain.** Revision 277753bd prices the plans with concurrent writes, and revision 4f90ac02 all other plans. The records call concurrent writes `overlap`.
- **Chip.** 242 cores of 256 inputs by 64 neurons with 4-bit weights, a buffer of 40,960 bytes and one DDR4 device for reloading.
- **Single load.** 33 networks whose weights the chip holds at once: five of the pool, eight that we shaped earlier (`artifact/experiments/equal_area_comparison`) and 20 that we shaped here.
- **Reloading.** 31 networks: the 11 networks of the pool with 4-bit weights and 20 that we shaped by the same rule with the same limits.
- **Design rule.** For a depth and a limit on the time at batch 64, the network with the most weights, or the one with the largest product of weights and multiply-accumulates.
- **Training.** 70 epochs in floating point and 30 epochs with quantization to 4 bits, with one teacher. Seed 0 for all networks, and seeds 1 to 5 for the networks near a choice. The accuracy is that of the training code on the 5,000 development images. No test image was read.
- **Choice.** For limits of 45, 58.4 and 100 us, the most accurate network of each side at seed 0. The comparison uses seeds 1 to 5.
- **Protocols.** We wrote the first protocol before the training for a single load, and the second one before the training for reloading. An amendment to the second one adds concurrent writes. We wrote it before we priced any of the shaped networks with them, and it keeps the declared comparison without them as it is.

## How It Was Run

1. `scripts/shaping/` finds the networks. `scan.py`, `fast.py` and `pick_nets.py` search all channels for a single load, and `rltable.py`, `rleval.py`, `rlscan.py`, `rlnear.py` and `rlfine.py` do so for reloading. `exact.py` and `recheck.py` test the search, and the programs `check_*.py` compare it with the toolchain.
2. `scripts/training/make_candidates.py` writes the training jobs, and `scripts/training/run_one.py` runs one of them with the training program of the pool.
3. `scripts/schedules/` searches the plans of each network and prices them. `ov_plan.py` plans with concurrent writes.
4. `scripts/comparison/values.py` writes `results.json` for the single loads. `two.py` and `final2.py` write the declared comparison (`results2.json`, `declared2.json`, `fronts2.json`). `ovtwo.py`, `ovfinal.py` and `ovfronts.py` repeat it with concurrent writes, and `robust.py` and `ovrobust.py` repeat it at 12 pairs of barrier time and clock.
5. `scripts/six_networks/` writes `table6.json`: the six networks of Table V at five batch sizes, other write times, 169 cores, random errors and the parts of the time.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/refinement/network_choice/table6.json` | the six networks of Table V: cost at batches 1 to 256, write times, 169 cores, random errors and the split of the time (Tables V, S35, S36, S38 and S39) | `nwtimeless`, `nwenergyratio`, `nwaweights`, `nwaacc`, `nwatk`, `nwath`, `nwato`, `nwaek` and 99 more |
| `records/refinement/network_choice/results.json` | the 20 networks shaped for a single load: seed 0, seeds 1 to 5, prices and the complete enumeration of the copies | `text_main_time_limits`, `text_nw_counted`, `text_nw_counted_result`, `text_nw_rule_channels`, `text_nw_rule_limits`, `text_nw_rule_cores`, `text_nw_rule_networks`, `text_nw_single_r18_s48_72_128_256` and 20 more |
| `records/refinement/network_choice/results2.json` | the declared comparison of both sides without concurrent writes, the accuracy counts of all networks, equal accuracy, and 12 pairs of barrier time and clock | `nwshapedreload`, `nwlowmid`, `nwgainhundred`, `nwlowhundred`, `nwgainbest`, `text_nw_opening_gains`, `text_nw_opening_best_mean`, `text_nw_opening_45` and 93 more |
| `records/refinement/network_choice/results_overlap.json` | the comparison with concurrent writes: choices, tests, equal accuracy, prices, and 12 pairs of barrier time and clock (Tables S31 to S34 and S37) | `text_main_robust`, `text_nw_opening_batch1`, `text_batch_one_both`, `text_nw_single_r18_w025`, `text_nw_single_r10_w050`, `text_nw_single_r18_w035`, `text_nw_single_r10_w071`, `text_nw_single_r18_w050` and 87 more |
| `records/refinement/network_choice/declared2.json` | the three declared choices with their test (first part of Table S33) | `text_main_limit_mid`, `text_main_limit_long`, `text_main_limit_short` |
| `records/refinement/network_choice/picks2.json` | the choices at seed 0 without concurrent writes | `text_nw_overlap_45` |
| `records/refinement/network_choice/picks_overlap.json` | the choices at seed 0 with concurrent writes, for the versions A and B of Table S33 | `nwgainmid`, `nwgainhundred`, `text_nw_opening_gains`, `text_nw_opening_45`, `text_nw_overlap_584`, `text_nw_overlap_100`, `text_nw_overlap_45`, `text_nw_version_b_45` and 2 more |
| `records/refinement/network_choice/seeds.json` | the counts of seeds 1 to 5 of the networks in a single load | `text_nw_seeds` |
| `records/refinement/network_choice/fronts.json` | the fronts with the new single loads and the networks of the pool with reloading | `nwfit`, `nwpoolfit`, `nwshapedfit`, `nwpoolreload`, `nwshapedreload`, `text_nw_pool_4bit`, `text_nw_pool_fit`, `text_nw_pool_reload` and 2 more |
| `records/refinement/network_choice/fronts2.json` | the fronts with the shaped networks on both sides, without concurrent writes | `text_nw_single_r18_w025`, `text_nw_single_r10_w050`, `text_nw_single_r18_w035`, `text_nw_single_r10_w071`, `text_nw_single_r18_w050`, `text_nw_single_r10_k097`, `text_nw_single_r34_s24_24_24_256`, `text_nw_single_r10_s56_128_256_384` and 6 more |
| `records/refinement/network_choice/fronts_overlap.json` | the same with concurrent writes, at seed 0 and with the means of five seeds (Fig. 11(c), Fig. S4) | `nwenergyfrom`, `text_nw_opening_energy`, `text_nw_rule_reload`, `text_nw_sides`, `text_nw_reload_r18_s40_80_160_312`, `text_nw_reload_r10_s64_128_240_480`, `text_nw_reload_r10_s72_144_256_408`, `text_nw_reload_r18_s48_96_184_312` and 30 more |
| `records/refinement/network_choice/PROTOCOL.md` | the protocol for the networks in a single load | none |
| `records/refinement/network_choice/AMENDMENT1.md` | its first amendment: the control and a correction of the planner that changes no network | none |
| `records/refinement/network_choice/AMENDMENT2.md` | its second amendment: more networks at seeds 1 to 5 | none |
| `records/refinement/network_choice/PROTOCOL2.md` | the protocol for the networks with reloading and for the comparison | none |
| `records/refinement/network_choice/PROTOCOL2_AMENDMENT1.md` | its amendment on concurrent writes | none |

## How to Read the Records

- **Names of networks.** `R18-w100` is ResNet-18 at full width, and `w071`, `w050`, `w035` and `w025` stand for the widths 1/sqrt2, 1/2, 1/(2 sqrt2) and 1/4. `R10-s128_224_256_256` is ResNet-10 with these channels in its four stages.
- **Counts.** An accuracy count is the number of correct images of 5,000. `five_seed_counts` in `results2.json` lists the seeds 1 to 5.
- **Versions.** In version A, only the 31 networks of Table S32 run with reloading. In version B, the 33 networks that fit may reload as well.
- **Plans.** `chosen` is the plan with the least energy within 0.5% of the least time, and `least_time` or `least` the fastest plan.
- **Test.** `mean_pp` is the mean difference over five seeds, `lower_pp` its one-sided 95% lower bound, and `d_images` the differences per seed in images.
- **Table V.** `a_batches/<network>/batches/<batch>/chosen` in `table6.json` gives time and energy, and `accuracy_mean_seeds_1_to_5` the accuracy.
- **Fronts.** `panels...` hold the steps of each side, `single` for a single load and `multi` for reloading, and `equal_cost_intervals...` the cost ranges in which each side is more accurate.
- `N1` and `N2` in `results.json` are the two networks that the first protocol chose at seed 0.

## Not Included

The trained checkpoints, the lists of plans and the price files of single plans are not published. The digests of the programs at the end of both protocols are left out, because they belong to our working copies. The scripts are published without comments, and the small C programs that some of them load are not part of this copy. A script that held settings of our machines is not published. The authors can be asked for them.
