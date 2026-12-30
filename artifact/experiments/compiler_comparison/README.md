# Comparison with Two Published Compilers

## What the Paper Reports

Section V-D and Fig. 8(a) and (b) compare our toolchain with PIMCOMP-NN and CIMFlow on the 80 classifiers of the conversion test.
Table S12 has a row for each compiler, and Table S4 lists the defect classes of prior toolchains.
Supplement Section S23 gives the protocol, the counts of omitted operators and the replay of the element mode.
The executions of the programs of PIMCOMP-NN and the traces of those of CIMFlow have a folder of their own (`artifact/experiments/compiler_programs`).
Supplement Section S24 and Fig. 9(b) compare our estimate with the simulator of CIMFlow (`artifact/experiments/simulator_weight_load`).

## Setup

- **Compilers.** PIMCOMP-NN at commit `0cfbfa55` in its default batch mode and in its element mode, and CIMFlow at commit `67f3da07`. In element mode we add the last-node entry that the documentation of PIMCOMP-NN asks for.
- **Networks.** The 80 torchvision classifiers with random weights, exported to ONNX. PIMCOMP-NN gets an input side of 224 (256 for Swin V2). CIMFlow uses its own fixed input side of 32.
- **Inputs.** 200 seeded random inputs, and a tolerance of a relative error of 1e-5 against ONNX Runtime.
- **Stages.** Accepted, compiled for the compiler's own cores, and computes the network. A program computes the network if it holds an instruction for every operator and, where it can run, if its outputs meet the tolerance.
- **Protocols.** We locked a first protocol for the default mode at the conversion test, and a second one for the input side of 224, the element mode and the count of instructions per operator. The printed counts use the second one.
- **Products of RegNetY.** Two networks with the published weights of torchvision show what happens to products in PIMCOMP-NN's default mode.

## How It Was Run

1. `scripts/second_protocol/export.py`, `export_e4.py` and `export_e5.py` export the networks and check each export against PyTorch. `scripts/second_protocol/inputs.py` draws the inputs.
2. Shell scripts run the front end and the back end of each compiler. They are not published.
3. `scripts/second_protocol/pim_count.py` and `cim_count.py` count the instructions per operator in the compiled programs.
4. `scripts/second_protocol/pim_replay.py` replays the programs of the element mode with PIMCOMP-NN's own verification class and compares the outputs with ONNX Runtime. `k2_drop.py` removes single instructions to show that the replay can fail.
5. `scripts/second_protocol/rebuild.py` reads the logs and programs and writes `results.json`.
6. `scripts/second_protocol/item10.py` and `item10b.py` plan ResNet-18 on the cores of CIMFlow with one copy of each kernel.
7. `scripts/pimcomp_inspection/` inspects the products of two RegNetY networks.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/revision/published_compilers/results.json` | the outcome of each network and compiler, the counts per stage and the instructions per operator | `pimcompelement`, `text_pimcomp_default_listed`, `text_pimcomp_default_others`, `text_pimcomp_element_replays`, `text_pimcomp_element_sides`, `text_pimcomp_path_walk`, `text_pimcomp_repaired`, `text_compilers_common_set` and 2 more |
| `records/revision/classifier_deployments/ours_column.json` | the counts of our toolchain | `text_main_compared_classifiers`, `text_main_undecided`, `text_ours_accepted`, `text_ours_built_cores` |
| `records/revision/classifier_deployments/classifier_rows.json` | our rows with unquantized weights | `text_classifiers_verified`, `text_classifiers_cores`, `text_main_classifiers_built`, `text_compilers_common_set`, `text_ours_tolerance`, `text_ours_built_cores`, `text_ours_rejected`, `text_ours_meet` and 7 more |
| `records/revision/cost_analyses/out/item10b.json` | our plans of ResNet-18 on the cores of CIMFlow | `text_cimflow_our_plans`, `text_cimflow_our_cores`, `text_cimflow_our_loads` |
| `records/tiers/paper_locks/cut/cut_exhibit_place/derived/exhibit_values.json` | the counts of the RegNetY products, published in part | `pimcompproducts`, `pimcompadditions`, `pimcompreplay` |
| `records/tiers/paper_locks/cut/cut_pimcomp_measure/out/control.json` | ONNX Runtime with products and with additions | none |
| `records/tiers/paper_locks/cut/cut_pimcomp_measure/out/replay_compare.json` | PIMCOMP-NN's verifier against ONNX Runtime | none |
| `records/tiers/paper_locks/cut/cut_pimcomp_measure/out/export_info.json` | the exported RegNetY networks and their inputs | none |
| `records/tiers/paper_locks/cut/cut_pimcomp_measure/out/toolchain_census.json` | our toolchain's conversion test on the two networks | none |
| `records/tiers/paper_locks/cut/cut_pimcomp_measure/out/toolchain_800_extra.json` | RegNetY-800MF's converted form in more detail | none |

## How to Read the Records

- `counts/C/<compiler>` in `results.json` counts the 80 classifiers: `accepted`, `compiled`, `computes`, and `classes` with the reason for each other outcome. The sets `A` and `B` are smaller sets of the protocol.
- `nodes/B batch/with_instructions_of_nodes` gives, per kind of operator, the operators with an instruction of all operators.
- `networks/<network>/<input side>` holds the outcome of each run with the last message of the compiler. `replay` gives the inputs within the tolerance and the largest relative error.
- Entries named `with_repaired_path_walk` belong to a copy of PIMCOMP-NN with one changed line, and the paper names them so.
- `control.json`: `<network>/<range>/logits` counts decisions that change if products are computed as additions.

## Not Included

The two protocols, the compiled programs, the exported networks and the shell scripts are not published. PIMCOMP-NN and CIMFlow are software of other authors, available from their publishers, and our changed copies of PIMCOMP-NN stay out for the same reason.
The run of the first protocol and the comparison of passes and loads behind the bars of PIMCOMP-NN and CIMFlow in Fig. 8(b) are not published. The data file of the figure holds the drawn values. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
