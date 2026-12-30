# Figure Scripts and Their Data

This folder rebuilds the twelve figures of the paper and the eleven figures of the supplementary material.
A figure script reads its data file, the style kit and the label table, so every figure rebuilds without the records zip.
The records zip holds the records that the data files were built from.

## Contents

- `scripts/fig_<name>.py`: the twenty-three figure scripts.
- `data/fig_<name>.json`: twenty-four data files. Each figure has one, except Fig. 4, which is a diagram without a measured value. Two more files hold single panels: `fig_agreement.json` is for Fig. 6(a), and `fig_corecounts.json` is for Fig. 8(b). Fig. 10(b) reads `fig_explored.json`, the data file of Fig. S7. `data/MANIFEST.sha256` holds the SHA-256 digest of each data file.
- `_style.py`: the style kit. It sets the printed sizes, the type face, the colors by role and the checks that a build runs on every figure.
- `labels.tsv`: the terms of the paper. A data file keeps the words of its records, and the kit prints the word of the paper in place of a whole string that the table lists. The columns are the word of the data file, the printed word and the figures.
- `make_all.py`: builds all figures or the ones named.
- `out/<name>.keys.json`: the twenty-three keys files of our build. A keys file lists every value that a figure draws with its key or its record.
- `tests/test_ink_overlap.py`: a test of the kit's check that two labels do not overlap.
- The other scripts in `scripts/` made the data files from the records. They are for provenance only (see Data Builders).

## Building the Figures

From this folder:

    python3 make_all.py --no-copy                 # all twenty-three figures into out/
    python3 make_all.py --no-copy fig_samearea    # one or more figures by name
    python3 tests/test_ink_overlap.py             # the test of the kit

`make_all.py` first compares each data file with `data/MANIFEST.sha256` and stops if one differs.
It then runs each figure script in its own process.
A script writes three files into `out/`: `<name>.pdf` at its printed size, `<name>.png` at 200 dpi and `<name>.keys.json`.
Without `--no-copy`, each script also copies its PDF into this folder.
Each script prints a report line that starts with `OK`, or with `FAIL` if a check of the layout finds a label too close to the edge or to another label. The figure is written in both cases.

## Version of matplotlib

Every figure of the paper and the supplement comes from matplotlib 3.11.1.
With this version, a build from this folder gives pages that equal those of the paper pixel for pixel at 200 dpi, and every layout check reports `OK`.
Seventeen scripts call `setup(line_box="ink")` of the style kit. This option gives a line of text the height that matplotlib used before version 3.11, for which these figures were laid out.

## Requirements

- Python 3.12 with matplotlib 3.11.1, NumPy and Pillow. We used Python 3.12.3 with NumPy 2.4.4 and Pillow 12.2.0.
- The diagram library sciviz at commit 945c459 of https://github.com/dyigitpolat/sciviz, for example `pip install "git+https://github.com/dyigitpolat/sciviz@945c459ad2eef830d9f4468ad6eae068cee94ebf"`. The kit puts the folder `sciviz` beside the checkout of this repository first on the import path. Without that folder, the kit imports the installed package.
- CairoSVG and the cairo library, which sciviz uses to write the PDF of Fig. 2. When `rsvg-convert` or `inkscape` is on the path, sciviz uses that program instead.
- `pdftoppm` and `pdfinfo` from poppler-utils, which the kit uses for the PNG and the size checks.
- The Noto Sans fonts. The kit loads every `NotoSans*-*.ttf` from `/usr/share/fonts/truetype/noto` (the Debian and Ubuntu package fonts-noto-core) or from the folder that the environment variable `FIG_FONT_DIR` names.

## Reading a Data File and a Keys File

Each drawn value in a data file carries its source: a record with the field in it, or the key of a number that the paper prints.
A source of the form `ledger:<key>` names a printed number by its key in our table of printed numbers, and the index in `artifact/numbers` gives its value, record and field. Keys that this version of the paper does not print any more are not in the index.
A path that begins with `records/` is a place in the records zip. Some data files also name records and notes that the zip does not hold. For those, the data file itself holds the values that the figure draws.
Version 2 in a source means this folder at the tag `tcad-records-v2` of the repository.
A digest beside a source belongs to our working copy of that file and can differ from the digest of the published file.
Some records use working names. The step "+ shared barriers" is barrier elimination, the step "+ overlapping inputs" is the batch pipeline, and "overlap" in the name of a record stands for concurrent writes.

## Figures, Data and Records

| Figure file | Figure | Records in the zip |
|---|---|---|
| `fig_capacity` | Fig. 1 | `records/08_significance/probes/arch/runs/capacity_census.json`<br>`records/frozen/cl5_exploration_t1_20261122T161849/11_wave2/explore/cl5/out_644b4c3bc5d7/capacity_counts.json` |
| `fig_toolchain` | Fig. 2 | `records/frozen/gate_and_test_read_t1_20261109T230030/e2e/test_read_out/test_read_result.json`<br>`records/frozen/gate_and_test_read_t1_20261124T231409/e2e/test_read_644b4c3bc5d7/test_read_out/test_read_result.json` |
| `fig_places` | Fig. 3 | `records/frozen/n2_cl7_t1_20261107T093743/11_wave2/n2_attention/r5_rerun_fig1_data/fig1_vit_block.json`<br>`records/frozen/census_baseline_t1_20261109T230030/tiers/fcap/runs/r5b_merged/summary.json` |
| `fig_invariants` | Fig. 4 | none: a diagram of the four invariants of Theorem 1 (Section IV), no measured value |
| `fig_replay` | Fig. 5 | none: a schematic with illustrative values, no measured value |
| `fig_exact` | Fig. 6 | `records/revision/random_tests/screen/report.json`<br>`records/frozen/exactness_block_t1_20261124T165039/exactness_block/644b4c3bc5d7_r3/w12/screen/report.json`<br>`records/frozen/exactness_block_t1_20261124T165039/exactness_block/644b4c3bc5d7_r3/w13/summary.json`<br>`records/frozen/exactness_block_t1_20261125T031754/exactness_block/644b4c3bc5d7_r3/e1/w15/configs/rows.jsonl`<br>`records/refinement/wrong_deployments/results.json` |
| `fig_invariance` | Fig. 7 | `records/revision/core_budgets/out/t3.json`<br>`records/revision/exploration/final/exp1.json`<br>`records/figures_v3/data/fig_invariance.json`<br>`records/frozen/routeb_budget_ladder_t1_20261120T183320/tiers/paper_locks/r20b/ladder/run/tables/t2/ladder_rows.jsonl` |
| `fig_compilers` | Fig. 8 | `records/revision/classifier_deployments/ours_column.json`<br>`records/revision/published_compilers/results.json` |
| `fig_estimates` | Fig. 9 | `records/revision/fpga_demonstration/closed_loop/comparison.json`<br>`records/revision/fpga_demonstration/closed_loop/data.json`<br>`records/revision/priced_results/out_rc3/cv7.json`<br>`records/revision/priced_results/out_rc3/loihi.json`<br>`records/revision/estimate_checks/cimflow/decompose.json`<br>`records/hardware/multicore/r5_card_session_3/read/readings/expectations.json`<br>`records/tiers/fidelity/uarea/build_r6/w9/unit_facts.json`<br>`records/tiers/fidelity/uarea/build_r6/w9_paper_644b4c3bc5d7/k02/fig_area_unit_data_r2.json` |
| `fig_space` | Fig. 10 | `records/refinement/exploration_time/results.json`<br>`records/refinement/exploration_time/figdata.json`<br>`records/revision/exploration/final/exp1.json`<br>`records/revision/exploration/final/v5_rows.json`<br>`records/tiers/fidelity/uarea/build_r6/w9_paper_644b4c3bc5d7/k02/fig_area_unit_data_r2.json`<br>`records/revision/priced_results/out_rc3/slots.json` |
| `fig_samearea` | Fig. 11 | `records/refinement/best_schedules/steps_both.json`<br>`records/refinement/best_schedules/barrier_dense.json`<br>`records/refinement/best_schedules/out/p14/curves.json`<br>`records/refinement/network_choice/fronts_overlap.json`<br>`records/refinement/network_choice/seeds.json` |
| `fig_writes` | Fig. 12 | `records/revision/write_error/n5/out/slots.json`<br>`records/revision/priced_results/out_rc3/fig_chipprops_b.json` |
| `fig_area_parts` | Fig. S1 | `records/tiers/fidelity/uarea/build_r6/w9_paper_644b4c3bc5d7/k02/fig_area_unit_data_r2.json` |
| `fig_card` | Fig. S2 | `records/hardware/multicore/r5_card_session_3/read/keys/keys.json`<br>`records/hardware/multicore/r5_card_session_3/read/readings/readings.json` |
| `fig_random_rules` | Fig. S3 | `records/revision/random_tests/single/single_conditions.json`<br>`records/revision/static_verification/detect/record/table.json`<br>`records/revision/random_tests/screen/report.json` |
| `fig_fronts_batches` | Fig. S4 | `records/refinement/network_choice/fronts_overlap.json` |
| `fig_batchsize` | Fig. S5 | `records/refinement/network_choice/table6.json` |
| `fig_gains` | Fig. S6 | `records/revision/figure_data/gains_test.json` |
| `fig_explored` | Fig. S7 | `records/revision/exploration/final/exp1.json`<br>`records/revision/exploration/final/v5_rows.json` |
| `fig_regime` | Fig. S8 | `records/revision/priced_results/out_rc3/regime.json` |
| `fig_fronts` | Fig. S9 | `records/06_build/headline_v46_pairs/r3_nominal/b/pairs_r3b_record.json`<br>`records/tiers/paper_v6/fix5/study_build/reread/keys.json`<br>`records/tiers/paper_v6/fix5/study_build/reread/out/read/P0.json`<br>`records/tiers/paper_v6/fix5/study_build/reread_time/out/time_fronts.json` |
| `fig_adc` | Fig. S10 | `records/frozen/cl6_t1_20261120T183429/11_wave2/explore/cl6/cifar10/records_644b4c3bc5d7/cifar10_summary_r2.json`<br>`records/frozen/cl6_t1_20261120T183429/11_wave2/explore/cl6/mnist_644b4c3bc5d7/summary.json`<br>`records/frozen/w34_adc_sweep_t1_20261120T183547/11_wave2/explore/cl6/w34/points_644b4c3bc5d7/collect_r4_t1.json` |
| `fig_block` | Fig. S11 | `records/frozen/n2_cl7_t1_20261107T093743/11_wave2/n2_attention/r5/n2b/acceptance/price_n2b.softmax.O8.json`<br>`records/frozen/n2_cl7_t1_20261107T093743/11_wave2/n2_attention/r5_rerun_fig1_data/fig1_vit_block.json`<br>`records/frozen/n2_cl7_t1_20261107T093743/11_wave2/n2_attention/r5_rerun_n2b512/certify_n2b.gate.softmax.O8.i512.json` |

Fig. 2 is a diagram of the stages of the toolchain. Its only measured values are the three test accuracies of ResNet-18.
In Fig. 6(a), the rows on the FPGA and on the tiled IR come from older records (`artifact/experiments/fpga_pass_time` and `artifact/experiments/per_deployment_check`).
The pass counts of Fig. 7 between the built deployments are plans, which the data file holds.
In Fig. 8(b), the bars of the two compilers come from an earlier comparison that is not published, and `data/fig_corecounts.json` holds them.
In Fig. 9(a), the data file holds the predicted time of each of the 91 explored designs, and `data.json` in the table counts them. The published areas of Figs. 9(c) and S1 come from the papers of the chips.

## Data Builders

The builders name the records that they read, and most of them import helper modules of our working repository that this folder does not hold, so a reader does not run them.
We publish them as provenance: each shows which field of which record a drawn value comes from and how a derived value was computed.

- `build_design_study_data.py` made the data files of Figs. 10, 11, S4, S5, S6 and S7 from the records and from the data files of version 2.
- `build_split_figures_data.py` made the data files of Figs. 6, 8, 9, S1 and S3. It divides the data files `fig_exact`, `fig_compare` and `fig_area` of version 2 among the present figures and adds the deployments of trained networks with one rule switched off, the runs on the FPGA and the explored designs. It also writes a data file with the areas against passes, which no figure of this version reads.
- `build_fig_<name>_data.py` made the data files of version 2. Those of `fig_adc`, `fig_block`, `fig_capacity`, `fig_invariance`, `fig_regime` and `fig_writes` hold the same values in this version. `patch_fig_invariance_data.py` replaced the rows of DenseNet-BC and PyramidNet-110 by their later deployments, and `merge_fig_samearea_data.py` added the gains of the third evaluation.

Three changes were made by hand after the builders. The schematic of Fig. 5 now draws the relay core. Fig. 2 has the three test accuracies. In Fig. 9(b), the upper end of the bar of the wider core is 3.97 in place of 3.98, which is the printed error of +297%.
The data files of `fig_places`, `fig_card` and `fig_fronts` do not have a builder in this folder.
