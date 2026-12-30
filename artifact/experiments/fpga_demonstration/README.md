# End-to-End Demonstration on the FPGA

## What the Paper Reports

Section V-E (A design from exploration to hardware) and Fig. 9(a) report the design that the exploration selected, its predicted and measured times and the order of 85 predicted runs.
Section V-B (Other executors) reports the comparison of pass outputs on eight bitstreams of five core geometries, and Supplement Section S26 adds the predicted classes.
Supplement Sections S19 and S20 with Table S5 give the pass-time formula and the details. The first timing model and Fig. S2 have a folder of their own (`artifact/experiments/fpga_pass_time`).

## Setup

- **FPGA.** An Alveo U55C board. ODIN and generated cores of other geometries run MNIST networks in passes.
- **Programs.** Deployment bundles of the toolchain from revisions before 0ed6a390. Revision 961ea346 verifies the plan of every bundle for every input, and its configuration words are equal (`artifact/experiments/static_verification`).
- **Pass-time formula.** Fixed clock cycles for each input event, output spike, configuration word and time step, and the waiting cycles.
- **Search.** Inputs and neurons of the core, the number of cores and the number of units that run passes at the same time, for a perceptron with 128, 256 and 10 neurons on the chip.
- **Predictions.** Recorded with their dates before the build and before each run.

## How It Was Run

1. `scripts/pass_time_formula/timing_law.py` solves the constants of the formula on calibration runs and tests it on other runs. `predict_from_bundle.py` predicts the passes of a bundle.
2. `scripts/closed_loop/search.py` prices every design with `model.py` and `census.py` and selects the one with the least estimated time per inference.
3. `scripts/closed_loop/predict_wave2.py` and `predict_extra.py` record the predictions of the runs.
4. The bitstreams are built and the runs are made with scripts of our FPGA host, which are not published.
5. `scripts/closed_loop/card_outcomes.py` and `compare.py` read the runs and write `comparison.json`.
6. `scripts/orders_of_runs/item8.py` orders the pairs of runs by the measured time, by the formula, by the linear model and by the estimate of the toolchain.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/fpga_demonstration/closed_loop/comparison.json` | one entry per run on the FPGA: design, network, predicted and measured time, compared pass outputs and classes | `cardchecksall`, `cardbitstreamsall`, `cardgeomsall`, `looptime`, `looptimewrite`, `loopchecks`, `text_loop_builds`, `text_board_idle_power` and 15 more |
| `records/revision/fpga_demonstration/closed_loop/data.json` | published in part: the search, the two predicted designs, the constants of the host and the scorecard | `text_main_wide_core`, `loopdesigns`, `text_fpga_selected_design`, `loopdeviceerr`, `text_main_host_time`, `text_loop_network`, `text_fpga_total_time_error`, `text_clock_predictions` and 5 more |
| `records/revision/fpga_demonstration/closed_loop/search/wide_mlp.json` | the search: every explored design with its estimated time and its use of the FPGA (the marks of Fig. 9(a)), new in version 3 | none |
| `records/revision/fpga_demonstration/card_existing/data.json` | published in part: the pass-time formula on each set of passes | `text_later_wide_passes`, `lawtestpasses` |
| `records/revision/fpga_demonstration/large_network/data.json` | published in part: the run of a larger MNIST network | `cardchecksall`, `cardpredictedall` |
| `records/revision/fpga_demonstration/builds/data.json` | published in part: the accuracy of the three deployments of the MNIST network | `loopaccuracy`, `text_loop_deployments` |
| `records/revision/cost_analyses/out/item8.json` | the 85 runs with predicted times and the order of their pairs | `loopdevicecampaigns`, `lawpairs`, `rankestimate`, `text_linear_order`, `text_largest_reversal` |
| `records/revision/per_event_verification/fpga_verdicts.json` | the verdict of each bundle | `fpgaplans` |

## How to Read the Records

- `cards` in `comparison.json`: `measured_certificates` gives the equal pass outputs of all compared ones, `measured_readouts` the equal classes, `pred_device_ms` the time predicted before the run and `measured_device_ms` the measured one. An entry without `predicted_at` was not predicted before its run.
- The arm `resident` keeps the weights, and `as_run` writes them in every pass. `K` is the number of units.
- The designs `loop_n16_u8` and `loop_n16_u16` are the selected geometry with 8 and with 16 units.
- `timing_law/sets` in the record of the formula: `role` separates calibration, test and control sets, and `law_error/exact_passes` counts the passes that the formula gives to the cycle. The supplement counts the test sets that the formula as solved predicts. The two sets named `refined` have another window length and need a further constant.
- `scorecard/server_tpi_error_range` is the error of the predicted total time, software of the host included.
- Names such as `session_12` replace the numbers of our run sessions.

## Not Included

The bitstreams, the bundles, the raw outputs of the runs and the records of the FPGA builds are not published, because they hold names and settings of our machines. One bitstream with a faulty control interface is excluded from the counts, as the paper states. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
