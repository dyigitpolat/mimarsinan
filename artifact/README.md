# Scripts, Records and Notes behind the Paper

This folder holds the material behind our paper "MimarSinan: A Correctness-Preserving Toolchain for Design-Space Exploration of In-Memory and Neuromorphic Chips".
Section I of the paper points to it. The toolchain is the rest of this repository.
This folder adds the supplementary material, the figure scripts with their data, the index of printed numbers, and a note with scripts for each experiment.
The records themselves are in one zip file on a release of this repository, which `RECORDS.md` describes.

This is version 2, for the revised paper. Version 1 belonged to the submitted paper and stays in the history of branch `tcad`.

## Layout

| Path | What it holds |
|---|---|
| `README.md` | This overview |
| `paper/supplementary_material.pdf` | The supplementary material of the paper: all proofs, and the setup and the further results of each experiment |
| `RECORDS.md` | The records zip: where to get it, how to unpack it, what it holds and what it does not hold |
| `VERSIONS.md` | The toolchain revisions that the paper and its supplement name, and the other tools that we ran |
| `numbers/index.md`, `numbers/index.json` | The index of printed numbers, 825 entries, with the record and field of each |
| `numbers/check_index.py` | A program that compares every entry of the index with its records |
| `figures/` | The seventeen figure scripts of paper and supplement, one data file per figure and the style kit (`figures/README.md`) |
| `experiments/<name>/` | One folder per experiment, 31 in all: a `README.md` and, for 30 of them, scripts |
| `notes/budget_study_details.md` | Two passages that complete Supplement Section S32, with the record and field of every value |

## Finding the Record behind a Printed Number

1. Look up the value in `numbers/index.md`. It groups the values of the paper and of the supplement by the section where they first print, in reading order. Each row gives the key, the value as printed, what it is, its class (measured, estimate, declared or published) and the record with the field that it reads.
2. A key such as `gaintime` is the name of the value in the source of the paper. The 226 keys that begin with `text_` belong to numbers that are typed in the text of the revision. Some of these entries hold several numbers of one sentence or one table row.
3. Download and unpack the records zip as `RECORDS.md` says. A record path such as `records/revision/equal_area/out/table6.json` is a path inside the zip. A path that begins with `figures/` is a file of this folder.
4. A field written `a/b/c` names the key `a`, then `b` inside it, then `c`, and a number among them is a position in a list, counted from 0. The first lines of `numbers/check_index.py` explain the few other forms.
5. Where a record stays out of the public copy, the entry names a stand-in: the publication and page of a value from the literature, the section of the paper for a setting of the study, or the reason why the record is not published. 20 entries have only such a stand-in.

With the zip unpacked in this folder, `python3 numbers/check_index.py` reads every field again, applies the rounding rule of the entry and prints each entry that does not agree. Python 3.10 or later is enough.

## Rebuilding a Figure

`figures/README.md` gives the requirements and the details. From the folder `figures/`:

    python3 make_all.py --no-copy                 # all seventeen figures into figures/out/
    python3 make_all.py --no-copy fig_samearea    # one or more figures by name

A figure script reads only its data file in `figures/data/`, the style kit and the label table, so every figure rebuilds without the records zip.

## Reading an Experiment's Folder

Each `README.md` under `experiments/` has these parts where they apply.

- **What the paper reports:** the sections, figures and tables.
- **Setup:** the toolchain revision, networks, chip descriptions, data and seeds.
- **How it was run:** the scripts in order.
- **Records:** a table of the records in the zip, what each holds and which keys of the index read it.
- **How to read the records:** the fields that a reader needs.
- **Not included:** what stays out, with the reason.

The scripts show how each experiment ran. They read and write files at their places in our working folders and call the toolchain at the revision that the note names, so most of them do not run unchanged from this folder.
Their paths begin with neutral folders: `/work/research` is our working repository, `/work/worktrees` holds checkouts of the toolchain, and `records/revision` stands for the working folder of the revision.

## Experiments

S and a number is a section of the supplementary material.

| Folder | Place in the paper | What it holds |
|---|---|---|
| `area_estimates` | Section V-D, Fig. 9, S13 | Leave-one-out area estimates against published chip areas, and area against scheduled passes |
| `attention_block` | Sections III-A and VI-C, Fig. 3(a), S34 | The ViT-Lite-7/4 attention block on dynamic-weight cores of three chips |
| `attention_block_seed_pairs` | S34, Table S20 | Five-seed pairs of the attention block on the development split |
| `classifier_deployments` | Section V-B, Fig. 8(a), S20 | The 78 converting ImageNet classifiers with 8-bit weights on 1,000 cores, built and verified |
| `co_design` | Section VI-B, S32, Table S19 | The rule that finds the smallest network first, against co-design and against chip-first rules |
| `compiler_comparison` | Section V-D, Fig. 8(a) and (b), Table II, S20 | PIMCOMP-NN in both of its modes and CIMFlow on the 80 classifiers, input side 224 |
| `conversion_test` | Section V-B, Fig. 3(b) | The conversion of 80 torchvision classifiers with random weights in double precision |
| `converter_precision` | S33, Fig. S4 | Accuracy against ADC bits on four networks |
| `core_geometry` | Section VI-B, S29 | The pre-registered tests of co-designed core geometry |
| `dram_interface_and_barrier` | Section VI-B, S28, Table S16 | Fewer cores that pay for a DRAM port, and pass barriers of 100 to 2,000 ns |
| `equal_area_comparison` | Section VI-B, Table V, Fig. 11, S28 | Multi-pass execution against the pipelined filling ResNet-10 on the same 242 cores, with its deployments |
| `equal_budget_scenarios` | S32, Table S18, Fig. S3 | The budget scenarios under the system cost model, the network pool and its seed pairs |
| `explored_space` | Section VI-A, Fig. 10, S30, S31, Fig. S2 | The exploration of 13 networks on 11 chip descriptions, the inherited accuracies and the regime map |
| `fpga_demonstration` | Sections V-B and V-D, S15, Table S4 | The pass-time formula, the selected design and the predicted and measured runs on the FPGA |
| `fpga_pass_time` | S14, Fig. S1, Fig. 8(c) | The first timing model on the FPGA |
| `host_cpu_pricing` | S34 | The effect of the energy of the host on the order of chips and on energy budgets |
| `imagenet_deployment` | Section V-C, Table III | ImageNet classifiers with their published weights on NeuRRAM descriptions |
| `leak_timing_adc` | Sections IV-A, V-B and V-C, S23, S25 | LIF deployments against the network, streamed LIF with a leak, a 6-bit ADC, and random deployments with leak |
| `multi_pass_fuzz` | Section V-B, Figs. 5 and 6(a), S23 | Random multi-pass plans against their single-pass plans under each semantics |
| `multiplier_width` | Section V-C, Table III, S24 | PyramidNet-110 with 24-bit and with 32-bit output multipliers |
| `per_deployment_check` | Section IV-B | The time of the static verification, the comparison of the tiled IR and the census of multipliers |
| `planner_comparison` | Section V-D, Table IV, S19 | Five planners on the network of COMPASS under one cost model |
| `printed_value_derivations` | several | The small scripts that derived counts, ranges and ratios of version 1 |
| `published_chip_estimates` | Section V-D, Fig. 8(c), S18 | Our estimates against the measured networks of a 16 nm chip, a 65 nm chip and Loihi |
| `random_deployments` | Sections IV-A, V-B and VII, Fig. 6, Table II, S23 | Randomized tests of Theorem 1, with all conditions kept and with one switched off |
| `sanafe_comparison` | Section V-B, Table II | Synchronized TTFS on the SANA-FE simulator against the golden model |
| `simulator_weight_load` | Section V-D, Fig. 8(c), S20, S21 | Our estimate against the simulator of CIMFlow |
| `static_verification` | Section V-B, S9, S11 | What the static verification finds without inputs, the plans of the FPGA runs, and 307 plans on two revisions |
| `test_read` | Sections V-A and VI-B, Tables III and V, S22 | The three registered evaluations on the CIFAR-100 test images |
| `trained_network_deployment` | Section V-C, Table III, Fig. 7, S27 | Trained CIFAR-100 networks at the marked core counts, with their verdicts |
| `write_error` | Section VI-C, Fig. 12(a), S26 | The accuracy of ResNet-18 under the published write errors of NeuRRAM and HERMES-64 |

## Preparation of This Copy

We prepared this copy from our working folders so that it holds nothing private and no detail of the computers we ran on.

- Python scripts are published without their comments and docstrings, except `numbers/check_index.py`, which we wrote for this copy.
- A script that named one of our machines, our job scheduler, a resource limit or an internal decision is not published, and shell scripts are not published. A note may still name what such a script did.
- In every text file, paths on our machines read as neutral paths, and the names of users, servers and clusters read as neutral words. The numbers of our run sessions on the FPGA read `session_01` and so on.
- In JSON records, a text value that held an internal note reads "(internal note withheld)". A key that described the setup of our machines reads `internal_note_<n>` or `withheld_<n>`, and its value reads "(withheld)".
- The protocols, which we wrote before the runs, are published without the lines on the computers that we used. A line under the title of each protocol says so.
- Eleven records are published in part. Each begins with a field `_note` that says so. `RECORDS.md` lists them.
- Four records join small files of one study in one file. A field `about` in each says so.
- No measured or computed number was changed.
- A digest that a record states for another file was taken on our working copy before these changes, so it can differ from the digest of the published file.

What is not included, by kind:

- Material of other authors: pages of published papers, the source and changed copies of other compilers, the datasets and their file lists, and published weights.
- Trained weights, checkpoints, built programs and outputs per image, and with them the predictions on the test images.
- The label of any test image.
- Internal working documents: plans, reports, reviews and logs.
- Job submission and machine setup.
- The protocols of the compiler comparison and the older records of that comparison (`RECORDS.md` gives the reason).

## License

The scripts, notes and data in this folder are under the repository's MIT license (`LICENSE` at the repository root).
The records zip on the release carries the same license and a copy of it.

## Citation

If you use this material, please cite the paper:

D. Y. Polat and W.-F. Wong, "MimarSinan: A Correctness-Preserving Toolchain for Design-Space Exploration of In-Memory and Neuromorphic Chips," manuscript, 2026.

```bibtex
@unpublished{polat_mimarsinan,
  author = {Dogukan Yigit Polat and Weng-Fai Wong},
  title  = {{MimarSinan}: A Correctness-Preserving Toolchain for Design-Space Exploration of In-Memory and
            Neuromorphic Chips},
  note   = {Manuscript},
  year   = {2026}
}
```
