# Three Evaluations on the CIFAR-100 Test Images

## What the Paper Reports

The paper evaluates the 10,000 CIFAR-100 test images three times, each time registered and locked before the run. Supplement Section S25 with Tables S10 and S11 says which printed column comes from which evaluation.

- **First evaluation**, revision e5f6bb37: the Code column of Table III for the quantized networks, the five-seed gains and tests of Table S43, and the attention test of Table S44.
- **Second evaluation**, revision 4525d405: the Test and Agree columns of Table III, the Code column of its LIF rows, and Table S17.
- **Third evaluation**, revision 961ea346: the gains over the filling ResNet-10 with their paired test, their deployed values and the gain without the teacher (Section VI-C, Table S40, Fig. S6, abstract), and the Test and Agree columns of DenseNet-BC and PyramidNet-110.

The records call an evaluation a read.

## Setup

- **Images.** The 10,000 images of the CIFAR-100 test split (`images` of each `test_read_result.json`), checked against the archive's digest before the read.
- **Toolchain.** The first evaluation ran on revision e5f6bb37. The second evaluation ran on revision 4525d405, whose label in the records, 644b4c3bc5d7, names the folder of the second evaluation's records. `artifact/VERSIONS.md` gives the commits.
- **Rows.** Each result lists its deployment rows (`deployment_rows`, the B0 rows of `artifact/experiments/trained_network_deployment` with their converted and LIF rows) and its checkpoint rows (`checkpoint_rows`, the training code's own evaluation of each checkpoint). The certificates run on the first 512 test images of each row (`K6.samples` and `certificates.K4.samples` of each deployment row).
- **Seed pairs.** The pairs of selected networks were fixed on seed 0 and read at seeds s1 to s5 (`n_seeds` and `printed.selection` of the selections' `pairs_result_record.json`). The ViT-Lite-7/4 pairs read the network with attention on dynamic-weight cores against the same network with attention on the host, with the margin of `margin_images` test images (the ViT-Lite-7/4 `pairs_result_record.json`). The development-split pairs of ViT-Lite-7/4 are documented in `artifact/experiments/attention_block_seed_pairs`.
- **Third evaluation.** 32 trained networks read by their training code and 22 deployments. The registration states the primary test, the descriptive comparisons, everything that was known before, and the rules. The deciding reading is the training code on a GPU, as in the training records. The registration had planned to keep the gains over half-width ResNet-18 from the first evaluation in the table of the gains, which is Table S40 now. Table S40 prints the new gains, and Section S25 and Table S43 print those of the first evaluation. Section S25 states this change and the differences: the new gain is 0.3 pp smaller for full width and 0.2 pp larger for width 1/sqrt2.

## How It Was Run

1. A lock script wrote the lock of a read once, before the read: the toolchain, the code digests, the digests of each row's configuration and result, and the reported quantities. It is not published because it holds settings of our machines.
2. A read script ran the read. It refused to start unless the lock existed and every digest in it still matched, extracted only the test batch, ran every locked row and wrote `test_read_result.json` and `test_read_done.json`. It is not published because it holds settings of our machines.
3. `scripts/read/eval_checkpoints.py` evaluates each trained checkpoint with its own training code (eval mode, float32, argmax over the logits). A program script ran each deployed program with the executor its development row used, and the int64 golden model on the first images. A shared module, which `eval_checkpoints.py` imports, held the paths, the seals and the digests that every part shares. Both are not published because they hold internal working notes.
4. `scripts/pairs/headline_v46_pairs/collect_pairs.py` and `scripts/pairs/vit_gate_pairs/collect_pairs.py` turn the read's seed-pair counts into the pre-registered readings (paired differences, one-sided bounds, Holm correction) and write `pairs_result_record.json`. They import the pair module `pairs_stats.py`, which lies in `artifact/experiments/equal_budget_scenarios/scripts/pairs` for the selections and in `artifact/experiments/attention_block_seed_pairs/scripts` for ViT-Lite-7/4, and a common pair module and a lock module of the seed pairs, which are not published.

`scripts/read/eval_checkpoints.py` is the version of the second evaluation. Our published copies of all scripts are stripped of comments and docstrings.
5. Third evaluation: `scripts/third_evaluation/programs.py` lists the networks and programs with their digests, `test_images.py` opens the test images only if the registration and all digests hold, `training_code.py` and `evaluate.py` read the networks and the deployments, and `analyse.py` applies the registered comparisons and writes `ANALYSIS.json`. The programs that ran the jobs and wrote the registration are not published, because they hold settings of our machines.

## Records

Paths are places in the records zip. Each `records/frozen/gate_and_test_read_<time>` folder is the frozen copy of one read's records, and `06_build` is the folder of the training runs whose seed pairs the read counts.

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/frozen/gate_and_test_read_t1_20261109T230030/e2e/test_lock.json` | lock of the first evaluation, published in part | `trharnrone`, `trharnrtwo`, `trharnrthree`, `trharnrfour`, `trharnrfive`, `trharnrtenone`, `trharnrtenhalf`, `trharndensenet` and 3 more |
| `records/frozen/gate_and_test_read_t1_20261109T230030/e2e/test_read_out/test_read_result.json` | result of the first evaluation | `trharnrone`, `trharnrtwo`, `trharnrthree`, `trharnrfour`, `trharnrfive`, `trharnrtenone`, `trharnrtenhalf`, `trharndensenet` and 16 more |
| `records/frozen/gate_and_test_read_t1_20261109T230030/06_build/headline_v46_pairs/pairs_result_record.json` | readings of the selection pairs | `trkpairmean`, `trhpairmean`, `text_gains_new_and_old`, `trkpairp`, `trhpairp` |
| `records/frozen/gate_and_test_read_t1_20261109T230030/06_build/vit_gate_pairs/pairs_result_record.json` | reading of the ViT-Lite-7/4 pairs | `trvitmean` |
| `records/frozen/gate_and_test_read_t1_20261109T230030/e2e/test_read_done.json` | completion record of the first evaluation | none |
| `records/frozen/gate_and_test_read_t1_20261124T231409/e2e/test_read_644b4c3bc5d7/test_lock.json` | lock of the second evaluation, published in part | `trrbcountrone`, `trrbcountrtwo`, `trrbcountrthree`, `trrbcountrfour`, `trrbcountrfive`, `trrbcountrtenone`, `trrbcountrtenhalf`, `trrbcountvitlite` and 1 more |
| `records/frozen/gate_and_test_read_t1_20261124T231409/e2e/test_read_644b4c3bc5d7/test_read_out/test_read_result.json` | result of the second evaluation | `trrbcountrone`, `trrbagreerone`, `trrbcountrtwo`, `trrbagreertwo`, `trrbcountrthree`, `trrbagreerthree`, `trrbcountrfour`, `trrbagreerfour` and 51 more |
| `records/frozen/gate_and_test_read_t1_20261124T231409/e2e/test_read_644b4c3bc5d7/test_read_done.json` | completion record of the second evaluation | none |
| `records/excerpts/vit_pairs_result.md` | word for word lines of the ViT-Lite-7/4 result note with the margin | `vitmargin` |
| `records/excerpts/headline_pairs_result.md` | word for word lines of the selections' result note with the seeds | `boundlevel`, `seedsword`, `seeds` |
| `records/revision/third_evaluation/REGISTRATION.md` | the registration of the third evaluation, sealed before it ran | none |
| `records/revision/third_evaluation/PROGRAMS.json` | the networks and programs of the third evaluation with their digests | none |
| `records/revision/third_evaluation/out/test/ANALYSIS.json` | its result: every count, the primary test and the descriptive comparisons | `gainboth`, `trrbcountdensenet`, `trrbagreedensenet`, `trrbcountpyramid`, `trrbagreepyramid`, `text_main_test_interval`, `text_evaluation_third`, `text_gains_new_and_old` and 17 more |
| `records/revision/figure_data/gains_test.json` | the per-seed counts that Fig. S6 draws | none |

## How to Read the Records

- `test_read_result.json`: `deployment_rows[*]` holds one deployed row each, named by `row`. `K9.correct` is its count of the test images, and `K13` counts the images whose deployed class equals the training code's (`agree_qat`, `agree_qat_fp64`). `certificates` holds the checks on the first images. `checkpoint_rows[*]` holds the training code's counts per device (`devices.<device>.counts`). `track_files` names the seed-pair files of the first evaluation and their validator.
- `test_lock.json`: both locks are published in part. Each holds only the fields that printed numbers read, as its `_note` says. In the lock of the first evaluation, `training_code.printed[*]` names, for each printed Code cell, its checkpoint row (`checkpoint_row`) and device (`device`). In `checkpoint_rows` of the first evaluation and `deployment_rows` of the second evaluation, an entry that a printed number reads gives the development-split count beside it (`e01_counts` with `kind`, and `e01` with `correct` of `images`), and every other entry is null, so that each entry keeps the place of its row in the lock.
- `pairs_result_record.json` of the selections: `cells.<cell>` gives the differences per seed in test images (`d_images`) and `mean_pp`, `sd_pp`, `lower95_pp`. `holm.<cell>` gives `p_holm` and `rejected`. `development` repeats the readings on the development split, printed beside the test reading and never replacing it.
- `pairs_result_record.json` of ViT-Lite-7/4: `primary.entries.<seed>` gives the correct counts with attention on dynamic-weight cores (`operand_correct`) and on the host (`twin_correct`) and their difference, `margin_images` the margin, and `spread` the accuracies per seed.
- `ANALYSIS.json`: `primary` holds the registered test with the counts of both networks per seed, `descriptive` the other comparisons, `deployed` the same gains with the deployed programs, and `each/<id>` the count of each network and deployment. `agree_float64` counts the images of the same class as the training code in double precision.

## Not Included

The lock script, the read script, the driver's module of machine settings, the common pair module and the run logs are not published because they hold settings of our machines. The program script, the shared read module, the fields of the two locks that no printed number reads, the test counts per seed of the seed-pair checkpoints, the lock module of the seed pairs, the two result notes and the design notes of the read are not published because they hold internal working notes or settings of our machines. The excerpts above quote the lines the paper reads, and `pairs_result_record.json` holds every reading. The trained checkpoints and the CIFAR-100 images are not published, the first because trained weights stay out of this copy and the second because the dataset is third-party material. The authors can be asked for any of these.
