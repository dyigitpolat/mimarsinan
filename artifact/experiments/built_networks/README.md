# Built Deployments of the Networks on 242 Cores

## What the Paper Reports

Section VI-C states that we built the networks of Table V for five seeds, and that the 30 verified deployments change no mean accuracy by more than 0.14 percentage points.
Supplement Section S33 (Built networks) with Table S30 gives the counts of each seed in the training code and after deployment, over 41 deployments of 35 trained networks.
All 20,500,000 output codes on the development split equal those of the integer network without core limits.
The plan of full-width ResNet-18 is also our fastest design on 242 cores in Table IV.

## Setup

- **Toolchain.** Revision c1bfcd4e for 24 deployments, revision 277753bd for two, and revision 4f90ac02 for the 15 deployments without concurrent writes. Revision c1bfcd4e also verifies the order of all writes on a core, and the two deployments of revision 277753bd pass this verification as well.
- **Networks.** The six networks of Table V with the training seeds 1 to 5, and ResNet-18 at width 1/sqrt2.
- **Plans.** The plans at batch 64 of Table V. For full-width ResNet-18 and width 1/sqrt2, we also built the plans without concurrent writes.
- **Chip.** 242 cores of 256 inputs by 64 neurons with 4-bit weights and a buffer of 40,960 bytes.
- **Images.** The 5,000 images of the development split. No test image was read.
- **Working names.** The records call concurrent writes `overlap`, and `package B3` stands for the earlier deployments of the same networks (`artifact/experiments/equal_area_comparison`).

## How It Was Run

1. `scripts/nets.py` names the networks with their checkpoints and plans, and `scripts/make_docs.py` writes one deployment document per network.
2. `scripts/row.py` maps, builds, verifies and runs one deployment. It uses `scripts/lean.py` and `scripts/parallel.py` for the build and the runs.
3. The same program runs a whole batch of 64 inputs on one set of cores with one buffer, in the order that the plan states and with the passes of each interval reversed. It uses the batch executor of the toolchain, or `scripts/chip_order.py` for a plan without concurrent writes.
4. `scripts/plan_rows.py` compares each program with the plan that we priced, and `scripts/training_code.py` evaluates each checkpoint with its training code.
5. `scripts/collect_row.py` writes the entry of one deployment, and `scripts/accuracy_table.py` joins all of them in `accuracy_table.json`.
6. `scripts/earlier_builds/` belongs to the two deployments of revision 277753bd, and `scripts/without_concurrent_writes/` to the 15 deployments of revision 4f90ac02. These folders hold only the files that differ from the ones above.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/refinement/concurrent_writes/accuracy_table.json` | the 41 deployments with the counts of the training code and of the deployment, and the means per network (Table S30) | `builtplans`, `builtshift`, `text_nw_built_plans`, `text_nw_built_verified`, `text_nw_built_codes`, `text_nw_built_differences`, `text_nw_built_lead`, `text_built_recorded_1` and 13 more |
| `records/refinement/concurrent_writes/deploy_paper/summary.json` | the 24 deployments of revision c1bfcd4e with their verdicts, compared outputs, conditions and the run of a whole batch | none |
| `records/refinement/concurrent_writes/deploy_summary.json` | the two deployments of revision 277753bd in the same form | none |

## How to Read the Records

- `rows` in `accuracy_table.json`: `recorded` is the count of correct development images in the training code, `deployed` that of the deployment, `codes_different` the output codes that differ from the network without core limits, and `commit` the revision. `kind` is `one load`, `reloading` or `reloading with overlap`.
- `total` holds the printed totals, and `means` the means over the seeds.
- An entry of `summary.json` is named after its network and seed. `C1` is ResNet-18 at full width, `C2` at width 1/sqrt2, `E1` ResNet-10 at full width, `E2` ResNet-18 with 56, 112, 192 and 384 channels, `E3` ResNet-10 with 128, 128, 256 and 256 channels, and `E4` ResNet-18 with 64, 128, 168 and 176 channels. `s2` is seed 2.
- `verified/theorem1` gives the verdict for every input, `conditions` lists what each deployment had to meet, and `batch_of_64` holds the run of a whole batch with the bytes written beside the computation and alone.

## Not Included

The trained checkpoints, the built programs and the outputs per image are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
