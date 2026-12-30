# Multiplier Width of PyramidNet-110

## What the Paper Reports

Section V-C and Table III give PyramidNet-110 with 32-bit output multipliers, and the other rows use 24 bits.
Supplement Section S28 explains the difference between a deployment and its training code and gives the counts at both widths.
Table S18 marks the core budgets at which PyramidNet-110 keeps its outputs.

## Setup

- **Toolchain.** Revision 267ad48e and a revision with the same mapping code, both parts of revision 961ea346. They place every trained quantization grid.
- **Network.** PyramidNet-110, trained on CIFAR-100 with 4-bit weights.
- **Images.** The 5,000 images of the development split.
- **Budgets.** `B0` is the single-pass deployment, `B1` and `B2` have a half and an eighth of the old single-pass core count, and `W05` has cores for half of the weights. The toolchain rejects `B3` and `B4`, the minimum- and the full-rewrite policy, by name.
- **References.** The training code in double precision, once with the weight codes of its own single-precision arithmetic and once in double precision throughout.

## How It Was Run

1. `scripts/smoke_member.py` and `scripts/pyr_row.py` build and run a row, and `scripts/batch8.py` repeats the first images in smaller batches.
2. `scripts/compare_row.py` compares a row with the training code and with the single-pass row.
3. `scripts/trace_ir.py`, `scripts/first_diff.py` and `scripts/laws.py` find the layer and the multiplier where the 24-bit deployment leaves the training code.
4. `scripts/derive.py` runs the other networks with 24 and with 32 bits on 64 images.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/multiplier_width/rows/S4.T-INT.b.*.256x256/compare.json` | the rows with 32-bit multipliers: correct images, agreement with the training code and differing outputs | `rbcountpyramid`, `text_pyramid_agrees`, `text_pyramid_double_codes`, `text_pyramid_other_five`, `text_pyramid_32_error`, `rbcheckpyramid` |
| `records/revision/multiplier_width_24_bits/rows/S4.T-INT.b.*.256x256/compare.json` | the same rows with 24-bit multipliers | `text_pyramid_24_bits`, `text_pyramid_correct` |
| `records/revision/multiplier_width/multiplier_width_64_images.json` | both widths for the other networks on 64 images | `text_main_multiplier_bits`, `text_main_multiplier_pyramid`, `text_multiplier_bits`, `text_pyramid_multipliers`, `text_other_multipliers`, `text_multiplier_64_images` |
| `records/revision/multiplier_width/PROTOCOL.md` | the protocol of the rows with 32 bits | none |
| `records/revision/multiplier_width_24_bits/PROTOCOL.md` | the protocol of the rows with 24 bits | `text_pyramid_other_five` |

## How to Read the Records

- `against_training_with_its_own_weight_codes` compares with the training code whose weight codes come from its own single-precision arithmetic, and `class_as_training_fp64` with the training code in double precision throughout.
- `reference/outputs_differ` compares a budget with the single-pass row.
- Supplement Section S28 prints `class_as_training_fp64` for both widths, 4,639 with 24 bits and 4,995 with 32 bits. The other five images come from ten weights of the last layer, whose codes round to the other side in double precision (`PROTOCOL.md` of the 24-bit rows).

## Not Included

The trained checkpoint, the built programs and the outputs per image are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
