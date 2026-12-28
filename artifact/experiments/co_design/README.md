# Orders of Chip and Network Design

## What the Paper Reports

Section VI-B (Co-design) proposes a rule: find the smallest network for each accuracy target, find the cheapest chip for each of these networks, and take the cheapest of these designs that reaches the target.
At nominal constants, the rule matches co-design at every target.
Supplement Section S32 (Orders of Chip and Network Design) and Table S19 compare it with rules that fix the chip first and test it on separate parts of the pool.

## Setup

- **Toolchain.** The estimate of revision 0ed6a390, with the host and one DRAM device.
- **Candidates.** The 48 networks of the pool (`artifact/experiments/equal_budget_scenarios`) on the study chips over a ladder of core counts.
- **Targets.** Every accuracy in steps of one development-split image, in four scenarios: batch 64, batch 16, and a loose and a tight scenario at batch 1.
- **Rules.** Network first, with the size counted in weight bits, weights, multiply-accumulates or activations, and chip first, with the largest chip of a type or the best chip for a reference network.
- **Parts of the pool.** Eleven parts by depth, width and weight bits, and 500 random halves.
- **Order of the work.** We chose the rule after we had seen the results, as the paper states.

## How It Was Run

1. `scripts/jobs_t7.py` lists the prices, and `scripts/t7_rows.py` prices each network on each chip.
2. `scripts/t7_merge.py` joins the prices, and `scripts/t7.py` applies every rule at every target and writes `t7.json`.
3. `scripts/t7_copies.py` repeats the reading with layer replication on the 242 cores.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/priced_results/out_rc3/t7.json` | every rule against co-design in every scenario, metric and cost case, and the separate parts of the pool | `ruleenergy`, `text_rule_time`, `text_rule_parts`, `text_chip_first`, `text_rule_smallest`, `text_rule_halves`, `text_rule_parts_worst`, `text_rule_targets` and 11 more |
| `records/revision/priced_results/out_rc3/slots.json` | the printed values of the priced results, among them the shares of the chip-first rules and the case of high energy constants | `onecopyshare`, `onecopyratio`, `onecopyarea`, `onecopytime`, `text_rule_high`, `sharedspeed`, `text_rule_high_two`, `ordcfabove` and 1 more |

## How to Read the Records

- `cells/1 devices|<scenario>|<energy or time>|<low, nominal or high>/rules/<rule>`: `pooled` is the rule with its last selection, `pick` the smallest network for the target alone. `above` counts the targets with a higher cost, and `worst_extra` is the largest extra cost as a fraction.
- The rules named `NF` fix the network first and those named `CF` the chip first.
- `heldout/<cell>/pooled` gives the same for each part of the pool. An empty entry means that the scenario has no design for this part.

## Not Included

The price files of the single designs are not published. The older comparison of version 1 of this artifact, on another rule and without DRAM idle power, is not part of the revised paper. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
