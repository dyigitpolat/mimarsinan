# Five Planners under One Cost Model

## What the Paper Reports

The present paper no longer prints this comparison. Supplement Section S32 (Planners on the Chips of COMPASS) with Table S26 prints a newer one, whose records are in `artifact/experiments/best_schedules`. From this folder, it takes only the search with cuts inside layers, the share of weight loading at batch 1 and the throughput that the COMPASS paper reports.
Version 2 of the paper compared with these records five planners on the ResNet-18 of COMPASS at two chip sizes and three batches, with a barrier after every pass.
It also gave the steps from one copy of each layer to layer replication and to the batch pipeline.

## Setup

- **Toolchain.** Revision 8239833f. For every network of these runs, revision 0ed6a390 gives the same plans.
- **Networks.** ResNet-18 at an input side of 224 with random weights, and VGG16 for the ratio elsewhere. The planners read shapes only.
- **Chips.** The COMPASS-geometry study with 256 and 576 arrays, a buffer of 1 MiB and one DDR4 device.
- **Planners.** Layer by layer, a greedy partition, the genetic search of COMPASS, our exact partition and our schedule with stationary layers. All five are our implementations and use one time model.
- **Search of COMPASS.** Population 100, 30 generations, four mutations and eight seeds. Table IV of version 2 printed the best seed with cuts inside layers, and Table S26 prints it now.
- **Costs.** Inferences per second with the host and one DRAM device.

## How It Was Run

1. `scripts/jobs.py` lists the runs, and `scripts/run.py` plans and prices each cell with `scripts/lib.py`.
2. `scripts/fine.py` runs the search with cuts inside layers, and `scripts/check_slices.py` composes the passes of these plans again.
3. `scripts/build.py` builds and verifies the plans at batch 1 and one plan at batch 2.
4. `scripts/collect.py` writes `slots.json`, and `scripts/item7.py` derives the ratios over the best seed.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/throughput/f4/out/slots.json` | the rates of all planners, the steps of the replication and the built plans | `thrload` |
| `records/revision/throughput/f4/PROTOCOL.md` | the protocol, written before the runs of record | none |
| `records/revision/cost_analyses/out/item7.json` | the search with cuts inside layers for each seed, the ratios and the steps | `text_main_write_time`, `text_main_barrier`, `text_sch_barrier_nominal`, `text_compass_search`, `text_sch_genetic_setting`, `text_sch_batch1_share`, `text_sch_barrier_nominal_peak`, `text_sch_plan_no_cuts` and 12 more |

## How to Read the Records

- `table/<network> <chip> <batch>/<planner>` in `slots.json`: `r18` is ResNet-18, `M` has 256 and `L` has 576 arrays. `host` is the rate with the host, `chip` the rate of the chip alone.
- `cells/<cell>/compass_cuts_inside_layers` in `item7.json` gives the best and the median seed, and `ratio_over_best_seed` divides our best schedule by it.
- `builds` in `slots.json` gives the verdict of each built plan.
- The protocol planned to print the median seed. Table S26 prints the best seed, which favors COMPASS, and the text of the supplement gives the medians.

## Not Included

The built programs are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
