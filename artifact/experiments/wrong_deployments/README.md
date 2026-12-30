# Wrong Deployments of Trained Networks

## What the Paper Reports

Section V-B (One rule switched off) with Fig. 6(b) and (c) asks whether an accuracy test notices a wrong deployment of a trained network.
Of 403 deployments with one mapping rule switched off, 276 compute wrong outputs, and an accuracy test with a tolerance of 0.5 percentage points accepts 217 of them.
The verification rejects all 276, and it accepts all 502 deployments with every rule in place.
The abstract, the introduction and the conclusion repeat these results.
Supplement Section S27 with Table S13 gives the counts per rule and tolerance and the test with single local faults.
Supplement Section S11 gives the counts of the detection test on small random networks, which we repeated with the repaired verification.
The first run of that test is in `artifact/experiments/static_verification`.

## Setup

- **Toolchain.** Revision b729db36 built and ran the deployments. The verdicts that the paper prints for the correct deployments come from revision 870b0bc1.
- **Repair.** On revision b729db36, the verification accepted 495 of the 502 correct deployments. It rejected seven deployments of one MNIST network, because their tiled IR keeps a chain of neurons that reaches no output. Revision 870b0bc1 follows every read from the outputs back and accepts them. It also checks the placed cores of more passes. All wrong deployments are still rejected.
- **Networks.** Nine trained networks with integer weights and thresholds: a quarter-width ResNet-18 and a densely connected network with 13 layers on CIFAR-100, and seven small networks on MNIST.
- **Semantics.** Three variants of LIF: streamed LIF, the re-encoding variant and the integrating variant of synchronized LIF. The records call the last two `windowed` and `integrating`.
- **Rules.** Eight rules, switched off one at a time in the code of the toolchain. The draw of each deployment also sets the core geometry, the core counts, the pass budget and the weights that stay on the chip.
- **Images.** All 5,000 development images of CIFAR-100 or 3,000 MNIST images that we held out of training. The test images are not used.
- **Single faults.** 124 correct programs with one planted local fault each, 24 of them in the integer quarter-width ResNet-18 of Table III.
- **Protocol.** We fixed the networks, the draws and the criteria before the first run of record. Four amendments changed only the run time or added the faults in the integer deployment.

## How It Was Run

1. `scripts/train_dense13.py`, `scripts/train_dense7.py` and `scripts/train_res10.py` train the networks that we added for this test, with the network definitions in `scripts/dense.py` and `scripts/res10.py`. The other networks come from earlier experiments and from the templates of the toolchain.
2. `scripts/jobs.py` lists the deployments. `scripts/deploy.py` draws one deployment, builds it with the rule off and with every rule in place, runs both on the images and verifies both. It uses `scripts/silent.py`, which holds the networks and the rules.
3. `scripts/faults.py` plants the local faults, and `scripts/int_faults.py` does so in the integer deployment.
4. `scripts/analyze.py` writes `results.json` and the tables. `scripts/recount.py` counts the images and classes again from the stored predictions.
5. `scripts/repaired_verification/verify.py` rebuilds every deployment from its seed on revision 870b0bc1 and verifies it again. `scripts/repaired_verification/tally.py` counts the verdicts, and `scripts/repaired_verification/outputs_again.py` repeats the runs of one network with their images.
6. `artifact/experiments/static_verification/scripts/detect.py` repeated the detection test on revision 870b0bc1.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/refinement/wrong_deployments/results.json` | one row per deployment: rule, network, chip, passes, differing outputs, changed classes, accuracy against the reference and the verdicts of revision b729db36 | `silentshare`, `text_main_accepted_intro`, `silenttol`, `silentnets`, `silentdrawn`, `silentwrong`, `silentmnist`, `silentpass` and 32 more |
| `records/refinement/wrong_deployments/rows.json` | the same deployments with their full draw and both runs, one entry per deployment | `text_correct_deployments` |
| `records/refinement/wrong_deployments/PROTOCOL.md` | the protocol with its four amendments | none |
| `records/refinement/accepted_deployments/verdicts.json` | the verdict of revision 870b0bc1 for every deployment, beside the recorded one | `text_main_accepted_intro`, `text_main_accepted`, `text_correct_deployments_revision`, `text_correct_deployments` |
| `records/refinement/accepted_deployments/out/detect/table.json` | the counts of the repeated detection test per rule, on revision 870b0bc1 | `text_static_agree`, `text_static_controls` |

## How to Read the Records

- `rows` in `results.json`: `kind` is `rule` for a deployment with one rule off and `fault` for a planted fault. `outcome` is `wrong outputs` if an output differs from the reference. Two rows have the outcome `every draw refused`, because the toolchain rejected every drawn chip, and they are not among the 403 deployments.
- `accuracy_change_pp` is the change against the correct deployment. `passes_accuracy_test/0.5` says whether the test with this tolerance accepts the deployment, and `passes_two_sided/0.5` is the test that also rejects a higher accuracy.
- `classes_differ` counts the images with another predicted class, and `images` counts all images of the row.
- `static_rejected` is the verdict without any image. `control` holds the deployment of the same draw with every rule in place.
- `rows/<deployment>` in `verdicts.json`: `off` and `on` are the new verdicts with the rule off and with every rule in place, and `recorded` those of revision b729db36.
- `table.json`: `differ_flagged` counts deployments with other outputs in which the verification finds a violated condition, `agree_flagged` the same among deployments whose sampled outputs agree, and `controls_flagged` among deployments with the condition on. The entry `all` adds the eight conditions. `H5-collapse+declared` is a second reading of one condition and is not part of the sum.
- The records name the rules by their conditions in the supplement: `H0`, `H1-theta`, `H5-collapse`, `H8`, `R1`, `R2`, `R4` and `R6` (Supplement Section S26 gives them in words).

## Not Included

The trained networks, the built programs, the predictions per image and the rows of the repeated detection test are not published. `detect.py` rebuilds those rows from their seeds. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
