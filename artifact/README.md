# Scripts, Records and Notes behind the Paper

This folder holds the material behind our paper "MimarSinan: A Correctness-Preserving Toolchain for Design-Space Exploration of In-Memory and Neuromorphic Chips".
Section I of the paper points to it. The toolchain is the rest of this repository.
This folder adds the supplementary material, the figure scripts with their data, the index of printed numbers, and a note with scripts for each experiment.
The records themselves are in one zip file on a release of this repository, which `RECORDS.md` describes.

This is version 3, for the refined paper. Version 1 belonged to the submitted paper and version 2 to the revised paper. Both stay in the history of branch `tcad`.
The notes and the index of printed numbers follow the refined text of the paper and of its supplementary material, `paper/supplementary_material.pdf`. All section, table and figure numbers are those of these two documents, unless a note names an earlier version.

## Layout

| Path | What it holds |
|---|---|
| `README.md` | This overview |
| `paper/supplementary_material.pdf` | The supplementary material of the refined paper with all proofs, setups and further results |
| `RECORDS.md` | The records zip: where to get it, how to unpack it, what it holds and what it does not hold |
| `VERSIONS.md` | The toolchain revisions that the paper and its supplement name, and the other tools that we ran |
| `numbers/index.md`, `numbers/index.json` | The index of printed numbers, 1,446 entries, with the record and field of each |
| `numbers/check_index.py` | A program that compares every entry of the index with its records |
| `figures/` | The scripts of the twelve figures of the paper and the eleven figures of the supplement, with their data files and the style kit (`figures/README.md`) |
| `experiments/<name>/` | One folder per experiment, 37 in all: a `README.md` and, for 36 of them, scripts |
| `notes/budget_study_details.md` | Two passages that complete Supplement Section S38, with the record and field of every value |

## Finding the Record behind a Printed Number

1. Look up the value in `numbers/index.md`. It groups the values of the paper and of the supplement by the section where they first print, in reading order. Each row gives the key, the value as printed, what it is, its class (measured, estimate, declared or published) and the record with the field that it reads.
2. A key such as `bdgaintime` is the name of the value in the source of the paper. The 822 keys that begin with `text_` belong to numbers that are typed in the text. Some of these entries hold several numbers of one sentence or one table row.
3. Download and unpack the records zip as `RECORDS.md` says. A record path such as `records/revision/equal_area/out/table6.json` is a path inside the zip. A path that begins with `figures/` is a file of this folder.
4. A field written `a/b/c` names the key `a`, then `b` inside it, then `c`, and a number among them is a position in a list, counted from 0. The first lines of `numbers/check_index.py` explain the few other forms.
5. Where a record stays out of the public copy, the entry names a stand-in: the publication and page of a value from the literature, the section of the paper for a setting of the study, or the reason why the record is not published. 52 entries have only such a stand-in.

With the zip unpacked in this folder, `python3 numbers/check_index.py` reads every field again, applies the rounding rule of the entry and prints each entry that does not agree. Python 3.10 or later is enough.

## Rebuilding a Figure

`figures/README.md` gives the requirements and the details. From the folder `figures/`:

    python3 make_all.py --no-copy                 # all figures into figures/out/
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
Their paths begin with neutral folders: `/work/research` is our working repository, `/work/worktrees` holds checkouts of the toolchain, and `records/revision` and `records/refinement` stand for the working folders of the revision and of the refinement.

Four folders hold results that the refined paper no longer prints, or prints only in part in its supplement: `co_design`, `dram_interface_and_barrier`, `equal_area_comparison` and `planner_comparison`. We keep them, because newer experiments use their networks and chips. The first lines of each note say what replaced the results.

The records of the refinement use a few working names. `overlap` stands for concurrent writes, `shared barriers` for barrier elimination, `multi-pass` for reloading, and `published` or `the reference` for the baseline.

## Experiments

S and a number is a section of the supplementary material. "Version 2" marks results that the refined paper no longer prints in this form.

| Folder | Place in the paper | What it holds |
|---|---|---|
| `area_estimates` | Sections V-E and VI-A, Figs. 9(c), 10(d) and S1, S18 | Leave-one-out area estimates against published chip areas, and area against passes |
| `attention_block` | Section III-A, Fig. 3(a), S40 | The ViT-Lite-7/4 attention block on dynamic-weight cores of three chips |
| `attention_block_seed_pairs` | S40, Table S44 | Five-seed pairs of the attention block on the development split |
| `best_schedules` | Section VI-B, Table IV, Fig. 11(a) and (b), S32 | The best schedules of ResNet-18 per cost metric with and without barrier elimination |
| `built_networks` | Section VI-C, S33, Table S30 | The 41 built and verified deployments of 35 trained networks on 242 cores |
| `classifier_deployments` | Section V-B, Fig. 8(a), S23 | The 78 converting ImageNet classifiers with 8-bit weights on 1,000 cores, built and verified |
| `co_design` | Version 2 | The rule that finds the smallest network first, against co-design and against chip-first rules |
| `compiler_comparison` | Section V-D, Fig. 8(a) and (b), S23, Table S12 | PIMCOMP-NN in both of its modes and CIMFlow on the 80 classifiers |
| `compiler_programs` | Section V-D, S23, Table S9 | The operators that the programs of both compilers omit, and what the programs compute |
| `conversion_test` | Section V-B, Fig. 3(b) | The conversion of 80 torchvision classifiers with random weights in double precision |
| `converter_precision` | S39, Fig. S10 | Accuracy against ADC bits on four networks |
| `core_geometry` | S34 | The pre-registered tests of co-designed core geometry |
| `dram_interface_and_barrier` | Version 2, S33 in part | Fewer cores that pay for a DRAM port, and pass barriers of 100 to 2,000 ns |
| `equal_area_comparison` | Version 2, S33 in part | Multi-pass execution against the pipelined filling ResNet-10 on the same 242 cores with a barrier after every pass, with its deployments |
| `equal_budget_scenarios` | S38, Table S43, Fig. S9 | The budget scenarios under the system cost model, the network pool and its seed pairs |
| `exploration_time` | Section VI-A, Fig. 10(a) and (c), S36, Table S42 | The time of a search over 174 plans of ResNet-18, with and without the reuse of one accuracy measurement |
| `explored_space` | Sections VI-A and VI-D, Figs. 10(b), 12(b), S7 and S8, S35, S37 | The exploration of 13 networks on 11 chip descriptions, the inherited accuracies, the batch bounds and the regime map |
| `fpga_demonstration` | Sections V-B and V-E, Fig. 9(a), S19, S20, Table S5 | The pass-time formula, the selected design and the predicted and measured runs on the FPGA |
| `fpga_pass_time` | S19, Fig. S2, Fig. 9(b) | The first timing model on the FPGA |
| `host_cpu_pricing` | S40 | The effect of the energy of the host on the order of chips and on energy budgets |
| `imagenet_deployment` | Section V-C, Table III | ImageNet classifiers with their published weights on NeuRRAM descriptions |
| `leak_timing_adc` | Sections IV-B, V-B and V-C, S26, S29 | LIF deployments against the network, streamed LIF with a leak, a 6-bit ADC, and random deployments with leak |
| `multi_pass_fuzz` | Section V-B, Fig. 6(a), S26 | Random multi-pass plans against their single-pass plans under each semantics |
| `multiplier_width` | Section V-C, Table III, S28 | PyramidNet-110 with 24-bit and with 32-bit output multipliers |
| `network_choice` | Section VI-C, Table V, Fig. 11(c), S33 | 33 networks in a single load and 31 with reloading on 242 cores, their training, prices and comparison |
| `per_deployment_check` | Section IV-C, S8, S26 | The time of the static verification, the comparison of the tiled IR and the census of multipliers |
| `planner_comparison` | Version 2, S32 in part | Five planners on the network of COMPASS under one cost model with a barrier after every pass |
| `printed_value_derivations` | several | The small scripts that derived counts, ranges and ratios of version 1 |
| `published_chip_estimates` | Section V-E, Fig. 9(b), S22 | Our estimates against the measured networks of a 16 nm chip, a 65 nm chip and Loihi |
| `random_deployments` | Sections IV-A, V-B and VII, Figs. 6(a) and S3, Table S12, S26 | Randomized tests of Theorem 1, with all conditions kept and with one switched off |
| `sanafe_comparison` | Section V-B, Table S12 | Synchronized TTFS on the SANA-FE simulator against the golden model |
| `simulator_weight_load` | Section V-E, Fig. 9(b), S23, S24 | Our estimate against the simulator of CIMFlow |
| `static_verification` | Section V-B, S11, S13 | What the static verification finds without inputs, the plans of the FPGA runs, and 307 plans on two revisions |
| `test_read` | Sections V-A and VI-C, Tables III and S40, S25 | The three registered evaluations on the CIFAR-100 test images |
| `trained_network_deployment` | Section V-C, Table III, Fig. 7, S31 | Trained CIFAR-100 networks at the marked core counts, with their verdicts |
| `write_error` | Section VI-D, Fig. 12(a), S30 | The accuracy of ResNet-18 under the published write errors of NeuRRAM and HERMES-64 |
| `wrong_deployments` | Section V-B, Fig. 6(b) and (c), S11, S27 | Deployments of nine trained networks with one mapping rule switched off, under an accuracy test and under the verification |

## Preparation of This Copy

We prepared this copy from our working folders so that it holds nothing private and no detail of the computers we ran on.

- Python scripts are published without their comments and docstrings, except `numbers/check_index.py`, which we wrote for this copy. The small C programs that some scripts of the refinement load are not published.
- A script that named one of our machines, our job scheduler, a resource limit or an internal decision is not published, and shell scripts are not published. A note may still name what such a script did.
- In every text file, paths on our machines read as neutral paths, and the names of users, servers and clusters read as neutral words. The numbers of our run sessions on the FPGA read `session_01` and so on.
- In JSON records, a text value that held an internal note reads "(internal note withheld)". A key that described the setup of our machines reads `internal_note_<n>` or `withheld_<n>`, and its value reads "(withheld)".
- The protocols, which we wrote before the runs, are published without the lines on the computers that we used. A line under the title of each protocol says so, and `RECORDS.md` names the protocols that lost more than such a line.
- Fourteen records are published in part. Each begins with a field `_note` that says so. `RECORDS.md` lists them.
- Six records join small files of one study in one file. A field `about` in each says so.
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
