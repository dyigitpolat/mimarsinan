# Leak, Spike Timing and ADC Precision

## What the Paper Reports

Section V-C (Spike timing, leak and ADC precision) deploys a trained network under streamed LIF with a leak and full-width ResNet-18 with a 6-bit ADC.
Section IV-B states in how many images a core count of the LIF deployments differs from the pretrained network, and the note of Table III how many weights of the LIF networks and of ViT-B/16 are on cores.
Supplement Section S29 with Tables S14 and S15 gives the setup.
Section V-B and Supplement Section S26 report the random deployments with leak and the RTL simulation with leak.

## Setup

- **Toolchain.** Revision 0ed6a390 for the trained networks. The random deployments with leak and the RTL simulation ran on the revision that added the leak, an ancestor of 0ed6a390.
- **LIF against the network.** The two LIF rows of full-width ResNet-18 in Table III, all 5,000 development-split images, one image at a time.
- **Streamed LIF with a leak.** A trained quarter-width ResNet-18, converted to streamed LIF with a window of 32 steps, 8-bit weights and the leak u - floor(u/8). Its settings come from training images.
- **ADC.** Full-width ResNet-18 with 4-bit weights and ADCs of 6 and 8 bits, whose range spans the largest sum on 512 training images.
- **Random deployments.** 1,000 accepted deployments for each of two semantics and two forms of the leak.

## How It Was Run

1. `scripts/a_compare.py` compares every spike count of the LIF deployments with the network, and `scripts/a_shares.py` counts the weights and multiply-accumulates on cores.
2. `scripts/r18s.py` writes ResNet-18 so that each addition is part of a convolution, `scripts/b_choose.py` selects the settings on training images, `scripts/b_session.py` and `scripts/b_build.py` build both deployments, and `scripts/b_net.py` computes the network step by step without code of the toolchain.
3. `scripts/c_row.py` and `scripts/c_run.py` run the plans with ADCs on the array executor of the toolchain, and `scripts/c_iii.py` runs cores that convert 128 rows at a time.
4. `scripts/random_deployments_with_leak/rand.py` runs the random deployments, and `mnist_leak.py` trains and simulates the MNIST network on ODIN's RTL.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/leak_timing_adc/out/A/A.json` | spike counts of the two LIF deployments against the network | `lifnimages`, `text_lif_window`, `text_lif_windows`, `text_lif_counts_differ` |
| `records/revision/leak_timing_adc/out/A_shares.json` | shares of weights and multiply-accumulates on cores | `lifweights`, `vitweights`, `text_lif_shares`, `text_vit_shares` |
| `records/revision/leak_timing_adc/out/B/B.json` | both deployments under streamed LIF with leak, the test with moved spikes and the separate simulator | `leaknetcores`, `leaknethalf`, `leaknetpasses`, `text_leak_settings`, `text_leak_shuffled`, `text_leak_shuffled_images`, `text_leak_simulator`, `text_leak_cores` and 3 more |
| `records/revision/leak_timing_adc/out/B/run_single_*.json` | the single-pass deployment on the first 1,000 images, in two parts | `text_leak_ordered` |
| `records/revision/leak_timing_adc/out/C/C.json` | every plan with a 6-bit or an 8-bit ADC | `adcrows`, `text_adc_equal_cores`, `text_main_adc_equal_cores`, `text_adc_rounded`, `text_adc_rows`, `text_adc_partial_rows`, `text_adc_bits`, `text_adc_row_b0` and 9 more |
| `records/revision/leak_timing_adc/PROTOCOL_AC.md` | the protocol of the tests of LIF and ADC | none |
| `records/revision/leak_timing_adc/PROTOCOL_B.md` | the protocol of the deployment with leak | none |
| `records/revision/leak_tests/final/r_on_leak_*_lif.txt` | counts of the random deployments with leak | `leakrandom` |
| `records/revision/leak_tests/final/mnist.txt` | the MNIST network with leak in RTL simulation | `leakrtl` |

## How to Read the Records

- `A.json`: `count_mismatches` counts differing spike counts, `count_mismatches_with_equal_entries` those that remain if both sides get equal segment inputs.
- `B.json`: `build_single` and `build_half` describe the two deployments, `run_single_shuffle` the test with spikes moved to random steps, and `network_step_by_step` the separate simulator.
- `C.json`: one entry per plan and ADC. `B0` has one pass, `W1`, `W05` and `B5L` have equal conversion groups, `R128` and `R512` have cores with 128 and 512 rows.
- The first line of each `r_on_leak_*.txt` is a JSON object with `accepted`, `equal` and `mismatches`. The names `streamed_lif` and `windowed_lif` stand for streamed LIF and for synchronized LIF with re-encoding.

## Not Included

The trained networks, the built programs and the outputs per image are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
