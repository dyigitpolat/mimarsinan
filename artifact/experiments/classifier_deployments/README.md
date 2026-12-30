# Deployments of 78 ImageNet Classifiers

## What the Paper Reports

Section V-B (Conversion test) states that 77 of the 78 classifiers that convert are built with 8-bit weights on 1,000 generic 22 nm cores and verified for every input.
Supplement Section S23 states that all 78 map, and it gives their passes and the count on one NeuRRAM chip.
The same programs with unquantized weights give our column of the compiler comparison in Fig. 8(a) (`artifact/experiments/compiler_comparison`).

## Setup

- **Toolchain.** Revision 0ed6a390, and revision 961ea346 for RegNetX-8GF. On revision 0ed6a390, the static verification rejects the program of RegNetX-8GF, because its schedule reads values before their producer has run. Revision 961ea346 orders the parts of a network by their producers.
- **Networks.** The 78 torchvision classifiers that convert in `artifact/experiments/conversion_test`, with random weights, at the input side of that test.
- **Chip.** 1,000 cores of 256 x 256 with 8-bit weights on generic 22 nm SRAM, activations and additions on the cores where possible.
- **NeuRRAM.** The plan only, 48 cores with 4-bit weights.
- **Limits.** 12 hours and 200 GB for one build. ViT-H/14 is planned only, because we estimate that its build exceeds these limits.

## How It Was Run

1. `scripts/member.py` converts, quantizes, plans and builds one classifier, runs the static verification and compares the outputs on eight images with the network without core limits.
2. `scripts/refs.py` holds the inputs and the reference outputs of the comparison with ONNX Runtime, and `scripts/eval64.py` decides an input above the tolerance in double precision.
3. `scripts/collect.py` counts the rows. `scripts/efficientnet_v2_l.py` compares the export of EfficientNetV2-L with the original network.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/classifier_deployments/classifier_rows.json` | every row of the study in one file: 78 integer deployments, the plans on NeuRRAM and the deployments with unquantized weights | `text_classifiers_verified`, `text_classifiers_cores`, `text_main_classifiers_built`, `text_compilers_common_set`, `text_ours_tolerance`, `text_ours_built_cores`, `text_ours_rejected`, `text_ours_meet` and 7 more |
| `records/revision/classifier_deployments/ours_column.json` | the counts of our column in Fig. 8(a) | `text_main_compared_classifiers`, `text_main_undecided`, `text_ours_accepted`, `text_ours_built_cores` |
| `records/revision/classifier_deployments/checks/efficientnet_v2_l.json` | the distance of the export of EfficientNetV2-L from the original network | `text_ours_undecided_errors` |
| `records/revision/classifier_deployments/PROTOCOL.md` | the protocol, written before the runs | none |

## How to Read the Records

- `integer/<row>` holds one classifier: `plan/generic/passes`, `built/equals_plan`, `static/verified_for_every_input` and `outputs/differing`. The field `built_verified_and_equal` says whether all of them hold. We added it when we joined the rows.
- `failed_on_0ed6a390` keeps the row of RegNetX-8GF that revision 0ed6a390 rejects.
- `real/<row>/outputs/within_1e5` counts the inputs of 200 on which the program meets the tolerance against ONNX Runtime, and `within_1e5_in_float64` the further inputs that a double-precision evaluation decides.
- `neurram/<row>/plan/neurram/mapped` states whether the classifier maps on one NeuRRAM chip.

## Not Included

The exported networks, their random weights and the built programs are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
