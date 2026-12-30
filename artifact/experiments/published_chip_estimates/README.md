# Estimates against Measured Chips

## What the Paper Reports

Section V-E (Published chips) and Fig. 9(b) compare our estimates with the published latency and energy of networks on a 16 nm chip, a 65 nm chip and Loihi.
Supplement Section S22 gives the setup.

## Setup

- **Toolchain.** Revision 0ed6a390. The chip descriptions of the two in-memory chips are `scripts/published_chips/jia2021_16nm.json` and `scripts/published_chips/jia2020_65nm.json` of this repository, and `scripts/published_chip_estimate.py` prices a network on them.
- **Networks.** A CNN with eight convolutions and three dense layers and ResNet-50 on the 16 nm chip, a CNN at 4 and at 1 bit on the 65 nm chip, and an MNIST network at 100 time steps on Loihi.
- **Host.** The four rows of the in-memory chips leave out the host, as the papers do. The row of Loihi includes it.
- **Blindness.** We knew hand estimates from the same constants before, so the comparison is not blind.

## How It Was Run

1. `scripts/published_chip_estimate.py` of the toolchain plans and prices each network on its chip description.
2. `scripts/chips.py` divides the estimates by the published values.
3. `scripts/loihi.py` prices the deployment records of three seeds with the shipped description of Loihi and the host.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/priced_results/out_rc3/cv7.json` | the four rows of the two in-memory chips: estimate, published value and ratio | `text_chips_time_all`, `text_chips_energy_all`, `text_ea_ranges` |
| `records/revision/priced_results/out_rc3/loihi.json` | the estimate of the MNIST network on Loihi and the published measurement | `text_chips_time_all`, `loihisteps`, `loihienergy`, `loihilatency`, `text_loihi_step_times`, `text_ea_ranges` |

## How to Read the Records

- `rows/<row>` in `cv7.json`: `time_ratio` and `energy_ratio` divide the estimate by the published value. `jia21` is the 16 nm chip, `jia20` the 65 nm chip.
- `energy_mj_over_measured` and `latency_s_over_measured` in `loihi.json` give the ratio at the low, nominal and high constants.

## Not Included

The three deployment records of the MNIST network on Loihi are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
