# Accuracy under the Write Error of Resistive and Phase-Change Cells

## What the Paper Reports

Section VI-D (Write error), Fig. 12(a) and the conclusion report the accuracy of ResNet-18 when every weight write programs a new error.
Supplement Section S30 with Table S16 gives the setup and all accuracies. Corollary 4 of the paper and Supplement Section S9 hold the theory.

## Setup

- **Toolchain.** Revision a0287d8b, a part of revision 961ea346. Its array executor draws one error per written cell and write.
- **Errors.** The published errors of NeuRRAM after three programming iterations (Wan et al., 2022, Extended Data Fig. 3d) at 0.1 s, 1 s and one day after the write, and of HERMES-64 with two devices per polarity (Le Gallo et al., 2023, Fig. 2c). We read them from the published figures.
- **Inputs.** Both chips apply signed inputs, so the first layer drives signed codes.
- **Network.** Full-width ResNet-18 with 4-bit weights, three training seeds, as trained and fine-tuned with the error of each chip.
- **Plans.** Four plans with one written copy of each kernel and five with a copy for every output position.
- **Readings.** 2,400 weight loads of 50 images for a mean with one copy, 128 deployments on all 5,000 development-split images for a standard deviation, and ten coupled draws for each pair of plans.

## How It Was Run

1. `scripts/training/write_error.py` and `harness.py` fine-tune each network with one new draw of the error per training batch. `export_net.py` and `export_errors.py` hand the networks to the toolchain, and `check_error_forward.py` compares the training code with the array executor.
2. `scripts/readings/jobs.py` lists the readings, and `scripts/readings/run.py` runs them with `lib.py`.
3. `scripts/readings/compare.py` compares the outputs of plans that hold the same error draws.
4. `scripts/readings/collect.py` writes `slots.json`.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/write_error/n5/out/slots.json` | every accuracy, standard deviation and comparison of the study | `text_noise_loss`, `text_main_noise_tuned`, `text_noise_tuned`, `text_main_noise_age`, `text_noise_age`, `text_noise_driven_codes`, `text_noise_seeds`, `text_noise_loads` and 17 more |
| `records/revision/write_error/n5/PROTOCOL.md` | the protocol with the plans, the draws and the printed readings, fixed before the runs | none |
| `records/revision/write_error/AMENDMENT_TRAINING.md` | the change of the training for signed inputs | none |
| `records/revision/write_error_model/digitize/wan3d.json` | the error of NeuRRAM, read from the published figure | none |
| `records/revision/write_error_model/digitize/gallo2c.json` | the error of HERMES-64, read from the published figure | none |
| `records/revision/priced_results/out_rc3/fig_chipprops_b.json` | the batch bounds of Fig. 12(b) | `text_main_endurance`, `text_main_resnet50_time`, `text_resnet50_rate`, `text_resnet50_batch` |

## How to Read the Records

- `over_seeds/chips/<chip>/<as trained or tuned>` gives the mean over three seeds and the value of each seed (`seeds`) for one copy, a copy per position, both standard deviations and the difference between the two.
- `slots/n5-passes_detail` counts the outputs that we compared between plans with equal error draws. `differing` is 0.
- `over_seeds/ageing` compares cells read one second and one day after the write. The plans `B5L` and `B5m` rewrite every tile, `B3` keeps 22% of the cells, and `B0` never rewrites a tile.
- `first_layer` gives the accuracy with an exact first layer, and `control` that of 30 further epochs without the error.
- `values/deployed` belongs to seed 0 as trained.

## Not Included

An earlier study drove the first layer with unsigned codes. We stopped it, because both chips apply signed inputs, and the paper does not use it. Its readings are not published. The trained and fine-tuned networks are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
