# DRAM Interface and Pass Barrier

## What the Paper Reports

Section VI-B prices two points that the main comparison leaves out.
The core area leaves out the DRAM interface, so full-width ResNet-18 also runs on fewer cores, which pay for one DRAM port.
The barrier at the end of each pass is an assumption of the estimate, so the time ratio is given for barriers of 100 to 2,000 ns.
Supplement Section S28 holds the details, with Table S16.

## Setup

- **Toolchain.** Revision 0ed6a390, the chip and the reference design of `artifact/experiments/equal_area_comparison`.
- **Port.** The area of one 64-bit DDR3 port of the first TPU, 3% of a die of at most 331 mm2 in 28 nm (Jouppi et al., ISCA 2017, Fig. 2 and Table 2).
- **Core counts.** 242, 204, 190, 170, 169, 168 and 160 cores. Our toolchain does not have a plan below 160 cores, because one copy of the largest convolution needs that many.
- **Selection.** The plan for each core count has the least sum of the time and 0.3 us per uJ at batch 16, the rule that selected the plan of Table V.

## How It Was Run

1. `scripts/arch40.py`, `scripts/recomb.py` and `scripts/point.py` search plans for each core count, and the toolchain prices them.
2. `scripts/barrier.py`, `scripts/barrier_table.py` and `scripts/break_even.py` price the pair at each barrier time and find the barrier at which both designs are equally fast.
3. `scripts/below.py` tries core counts below 160. `scripts/results.py` writes `RESULTS.json`.
4. `scripts/deployment_169_cores/` builds the plan for 169 cores for seed 1 and compares its outputs on all 5,000 development-split images.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/dram_interface/RESULTS.json` | plans per core count, the barrier table and the area of the port | `text_barrier_range`, `text_port_fewer_cores`, `text_port_area`, `text_port_ratios`, `text_ea_barrier_64`, `text_ea_barrier_16`, `text_ea_barrier_best`, `text_ea_port` and 8 more |
| `records/revision/dram_interface_169/out/plan_check.json` | the plan for 169 cores as the toolchain generates it, with its price | none |
| `records/revision/dram_interface_169/out/run/rows/C1s1.T-INT.b.B6p.256x64/b3.json` | the deployment on 169 cores for seed 1: verdict, passes and compared outputs | none |

## How to Read the Records

- `cores/<count>/plans` lists the plans of a core count, and `chosen` names the plan of each selection rule. Table S16 prints the plan named `rule of k137`.
- `barrier/fixed/K<batch>|<barrier in ns>` gives the pair with the plans of Table V, and `barrier/best` with the best plans at each barrier.
- `barrier_break_even_ns` gives the barrier at which both designs are equally fast.
- The records of both parts name the plan of Table V by its job name `k137`.

## Not Included

The built program and the per-image outputs of the deployment on 169 cores are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
