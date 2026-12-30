# Verification for Every Input

## What the Paper Reports

Section V-B states that the static verification alone, which does not see any input, finds a violated condition in all deployments that differ when one condition is switched off.
Supplement Section S11 gives its counts on the other deployments, on deployments with the condition switched on, and on per-event cores with injected faults.
The printed counts of the first two come from a repetition of the test on revision 870b0bc1 (`artifact/experiments/wrong_deployments`), which finds one more violated condition than the run of this folder.
Section V-B also states that each deployment plan that ran on the FPGA is verified for every input.
Supplement Section S13 compares 307 recorded plans with the plans of revision b729db36 and of the released toolchain.

## Setup

- **Toolchain.** The switched-off conditions ran on revision 0ed6a390, and the static verification that rejects a violated condition is a part of revision 961ea346. The tests on per-event cores ran on a part of revision 961ea346.
- **Deployments.** The 8,000 accepted random deployments of `artifact/experiments/random_deployments` with one of eight conditions switched off, and the same random seeds with the condition on.
- **Per-event cores.** Nine kinds of faults with 500 accepted random deployments each, and 1,500 deployments without a fault.
- **FPGA.** The 24 bundles that ran on the FPGA. They hold 19 distinct plans.
- **Plans.** 307 recorded deployment documents of the revision, planned again.

## How It Was Run

1. `scripts/detect.py` rebuilds each random deployment from its seed and runs the static verification without inputs.
2. `scripts/detect_events.py` does the same on per-event cores with one injected fault.
3. A script rebuilds the plan of every bundle that ran on the FPGA, verifies it and compares its configuration words. It is not published. `scripts/table.py` prints the table.
4. `scripts/plans_of_two_revisions/dump.py` writes the plan of a document on one revision, and `compare.py` compares the plans of two revisions field by field.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/static_verification/detect/record/table.json` | counts per switched-off condition | `detectdiffer` |
| `records/revision/static_verification/detect/PROTOCOL.md` | the protocol of this test | none |
| `records/revision/per_event_verification/detect/record/table.json` | counts per injected fault on per-event cores | `text_per_event_faults`, `pefaults`, `text_per_event_correct` |
| `records/revision/per_event_verification/detect/PROTOCOL.txt` | its protocol | none |
| `records/revision/per_event_verification/fpga_verdicts.json` | the verdict of each bundle that ran on the FPGA, joined into one file, and the comparison of the configuration words | `fpgaplans` |
| `records/revision/static_verification/plans_compared.json` | the first comparison of the 307 plans, with the order of the parts by their producers | `text_plans_compared` |
| `records/refinement/plan_comparison/plans_18dc138e.json` | the comparison of the 307 corrected plans with revision 18dc138e, a part of b729db36 | `text_plans_again` |
| `records/refinement/plan_comparison/plans_f374792a.json` | the same comparison with revision f374792a, a part of the released toolchain c1bfcd4e, with concurrent writes switched off | `text_plans_again` |

## How to Read the Records

- `differ_flagged` counts differing deployments in which the static verification finds a violated condition, `agree_flagged` the same among deployments whose sampled outputs agree, and `controls_flagged` among deployments with the condition on.
- `H5-collapse+declared` is a second reading of one condition and is not part of the printed sums. The entry `all` includes it, so the printed counts add the eight conditions.
- `bundles/<name>/recorded_program/digest` in `fpga_verdicts.json` names the plan. Bundles with equal digests share one plan.
- `result/equal` in `plans_compared.json` counts 305 equal plans. The document of DenseNet-BC lacks two trained grids and is refused by the later revision. Its corrected document gives an equal plan, which makes 306. The plan of RegNetX-8GF differs.
- `equal` in the two records of `plan_comparison/` counts 307 equal plans. Their reference holds the corrected plan of RegNetX-8GF. `refused` lists documents that the toolchain rejects. The commits after f374792a change only the static verification, the batch executor and tests.

## Not Included

The rows per random deployment are not published. `detect.py` rebuilds them from their seeds. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
