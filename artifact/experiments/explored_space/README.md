# Exploration of Chips and Networks

## What the Paper Reports

Section VI-A (Explored space) and Fig. 10(b) report the exploration of 13 networks on 11 chip descriptions and the sampled candidates that we built.
Supplement Section S35 gives the setup, Table S41 and Fig. S7, which shows the lifetime at one measured accuracy and the least batch for each limit.
Supplement Section S37 with Fig. S8 gives the regime map.
Section VI-D (Minimum batch size) and Fig. 12(b) use the batch bounds.
The time of a search over the plans of one network has a folder of its own (`artifact/experiments/exploration_time`).
Section I takes its count of chip-network pairs beyond capacity from an earlier capacity count, which this folder also names.

## Setup

- **Toolchain.** Revision 8239833f priced the exploration, and revision 0ed6a390 built the plans of the pretrained networks. For every network of these runs, both give the same plans. The deployments of DenseNet-BC come from revision 267ad48e.
- **Networks.** Thirteen networks with random weights, and ResNet-18, DenseNet-BC and ViT-Lite-7/4 with their trained weights.
- **Chips.** Eleven chip descriptions. The toolchain rejects every network on ODIN here, because ODIN cannot reuse a stored kernel at other positions.
- **Design points.** Every chip stores each kernel at most once. The core counts are shares of the count that holds one copy of each kernel, two orders of layers, batches 1, 16 and 64, and two weight stores. `PROTOCOL.md` fixes them.
- **Limits.** A service life of 43,800 hours and 30 inferences per second, with the host included.

## How It Was Run

1. `scripts/exploration/jobs.py` lists the pairs, and `scripts/exploration/run.py` plans and prices every configuration with `scripts/exploration/lib.py`.
2. `scripts/exploration/sample.py` selects one configuration per pair by a fixed random seed, and `scripts/exploration/build.py` builds it and compares it with its estimate pass by pass.
3. `scripts/exploration/accuracy.py` gives each candidate of a pretrained network the accuracy of the verified deployment with the same computation parameters.
4. `scripts/deployments/` builds and verifies the 18 plans behind these candidates.
5. `scripts/exploration/collect.py` writes `exp1.json`. `scripts/rates_and_regimes/item6.py` counts why configurations miss the rate, and `scripts/rates_and_regimes/regime.py` sorts the candidates into regimes.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/exploration/final/exp1.json` | the counts of the exploration, the configurations per limit, the candidates of the pretrained networks and the batch bounds | `lifefloor`, `rate`, `clfivechips`, `clfivenetworks`, `planebuilt`, `hermessharedrate`, `hermessharedlife`, `expconfigs` and 29 more |
| `records/revision/exploration/final/v5.json` | the 18 plans behind the candidates, built and verified | none |
| `records/revision/exploration/final/v5_rows.json` | the plan behind each of the 42 configurations | none |
| `records/revision/exploration/PROTOCOL.md` | the protocol with its amendment, written before the first priced point | none |
| `records/revision/exploration_deployments/PROTOCOL.md` | the protocol of the 18 deployments | none |
| `records/revision/exploration_deployments/hostgrid/s1_rows.json` | the deployments of DenseNet-BC with every trained grid at each core budget | `rbcheckdensenet` |
| `records/revision/exploration_deployments/hostgrid/rows/B0/result.json` | its single-pass deployment | `rbcountdensenet` |
| `records/revision/cost_analyses/out/item6.json` | candidates that reach the rate, and configurations that miss it without any weight write | `ratemissneurram`, `ratemissisaac`, `ratemeet` |
| `records/revision/priced_results/out_rc3/regime.json` | the regimes of the candidates beyond capacity in every cost case | `regimefree`, `regimewrite`, `regimetime`, `regimeenergy`, `regimekeeptime`, `regimekeepenergy` |
| `records/revision/priced_results/out_rc3/fig_chipprops_b.json` | the two batch bounds of Fig. 12(b) | `text_main_endurance`, `text_main_resnet50_time`, `text_resnet50_rate`, `text_resnet50_batch` |
| `records/frozen/cl5_exploration_t1_20261122T161849/11_wave2/explore/cl5/out_644b4c3bc5d7/capacity_counts.json` | the capacity count of Section I and Fig. 1 | `capimagenet` |
| `records/08_significance/probes/arch/runs/capacity_census.json` | the weight counts and chip capacities of Fig. 1 | none |
| `records/excerpts/exploration_cost_marks.md` | the lines that state which costs each chip description gives | `clfiveaxessram`, `clfiveaxesneurram`, `clfiveaxeshermes`, `clfiveaxesgeneric`, `clfiveaxesisaac`, `clfiveaxescompass`, `clfiveaxesisaacstudy`, `clfiveaxesvr` |

## How to Read the Records

- `text` in `exp1.json` holds the printed counts. `table_feasible/<chip>/by_batch/<batch>` counts the configurations that rewrite weights and meet each limit.
- `networks` holds the candidates of the pretrained networks, and `batch_bounds` the least batch for the service life and for the rate of each configuration.
- `candidates_refused` counts rejected candidates.
- `exp1/by_axis/<time or energy>` in `regime.json` counts the candidates per regime. `same_in_every_case` counts those that keep their regime in every cost case.

## Not Included

The price files of the single configurations and the built programs are not published. `exp1.json` holds every point that Fig. 10(b) and Fig. S7 draw. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
