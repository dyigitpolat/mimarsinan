# Records Zip

The records behind the numbers and figures of the paper are not in the source of this repository.
They are in one zip file on a release of the repository.

| Item | Value |
|---|---|
| File | `mimarsinan-tcad-records-v3.zip` |
| Release | the release tagged `tcad-records-v3` of https://github.com/dyigitpolat/mimarsinan |
| Download address | https://github.com/dyigitpolat/mimarsinan/releases/download/tcad-records-v3/mimarsinan-tcad-records-v3.zip |
| Size | 14,846,614 bytes |
| SHA-256 | `ffc447d58411e86ab706f6fb68af83be22dfde64fa7b55b3afe6df8facf2ab0b` |
| Unpacked | 820 records, 174 MB, with a copy of the MIT license of the repository, a short README and a list of checksums, all under one folder `records/` |

## Unpacking

The notes in this folder and the index of printed numbers write every record as a path that begins with `records/`.
Unpack the zip inside this folder, `artifact/`, so that those paths resolve from here:

    cd artifact
    curl -LO https://github.com/dyigitpolat/mimarsinan/releases/download/tcad-records-v3/mimarsinan-tcad-records-v3.zip
    sha256sum mimarsinan-tcad-records-v3.zip
    unzip mimarsinan-tcad-records-v3.zip
    sha256sum -c records/SHA256SUMS
    python3 numbers/check_index.py

The digest that the first `sha256sum` prints should equal the one in the table above.
The second one checks every record against the list in the zip.
The last command compares every entry of the index of printed numbers with its record.

## Versions 1 and 2

Version 3 holds every record of version 2 at the same path and with the same bytes, and it adds the folder `records/refinement/` and one record of the FPGA, `records/revision/fpga_demonstration/closed_loop/search/wide_mlp.json`. Version 3 therefore replaces version 2, and a reader needs only version 3.
`mimarsinan-tcad-records-v2.zip` on the release `tcad-records-v2` belongs to the revised version of the paper (14,306,871 bytes, SHA-256 `37b6857e93efea1de8a8482d9fa61b15f0d1f8c0ffcfa4f52c924b34c2dd417e`).

`mimarsinan-tcad-records-v1.zip` on the release `tcad-records-v1` belongs to the submitted version of the paper (97,298,093 bytes, SHA-256 `0a745ae453e4cfa626917c4f0b38f85d479661608a66ac4914c0480bef6be74a`).
The later versions do not need it. The 636 records of version 1 that the revised paper still used are in versions 2 and 3 at the same paths and with the same bytes.
Versions 2 and 3 leave out the records of version 1 that the revised paper no longer named. Among them are the three regime maps, the earlier comparison of co-design and the measurements of PIMCOMP-NN on ResNet-18, whose results have newer records.

## Folders of the Zip

The records of the refined paper are under `records/refinement/`, and those of the revision under `records/revision/`, one folder per study.
Some records of the revision hold results that the refined paper no longer prints. The table below marks them with "version 2".
The other records come from the submitted version and keep the place they had there. Under `records/frozen/`, each folder holds a copy of a set of records that we froze at one point of the study, and most of these names end in the date and time of the copy.
A folder or file name that carries a 12-digit hexadecimal digest, such as `644b4c3bc5d7`, names the source of the toolchain that ran. `VERSIONS.md` gives its commit.
Records and scripts use working names of the study. `rc3` in a name stands for revision 0ed6a390, a "read" of the test images is an evaluation, and a "slot" is a printed value.
In the records of the refinement, `overlap` stands for concurrent writes, `shared barriers` for barrier elimination, `multi-pass` for reloading, and `published` or `the reference` for the baseline. `S1` is a schedule with a barrier after every pass, and `S2` one with a barrier after every sample.

| Folder | Files | Size | What it holds |
|---|---|---|---|
| `06_build` | 9 | 657 kB | The 48 networks of the pool, the system cost model, the selections and the pairs at the nominal point, and the indices of the CIFAR-100 development split |
| `08_significance` | 1 | 67.3 kB | The network weights against published chip capacities (Fig. 1) |
| `10_wave1` | 1 | 33.1 kB | The runs of the separate simulator, which switches off conditions that the code cannot switch off |
| `13_geometry_study` | 3 | 382 kB | The tests of co-designed core geometry: every reading, the label counts and the plan, the plan in part |
| `e2e` | 21 | 7.04 MB | Results and configurations of the LIF deployments, as converted and fine-tuned (Tables III and S17) |
| `excerpts` | 4 | 9.97 kB | Lines quoted word for word from documents that stay out, each block with the line numbers of the original |
| `figures_v2` | 1 | 623 B | The data of Table I, published in part |
| `figures_v3` | 2 | 215 kB | Earlier figure data files that printed numbers read |
| `frozen/census_baseline_t1_20261109T230030` | 1 | 127 kB | The summary of the conversion test (Fig. 3(b)) |
| `frozen/cl5_exploration_t1_20261122T161849` | 1 | 20.2 kB | The capacity counts of Section I |
| `frozen/cl6_t1_20261120T183429` | 31 | 144 kB | The ADC grid on MNIST and CIFAR-10 (Fig. S10) |
| `frozen/event_census_static_check_t1_20261124T164942` | 76 | 320 kB | One static verification per deployed program |
| `frozen/exactness_block_t1_20261124T165039` | 2 | 135 kB | The older report of the randomized tests and the summary of the random multi-pass plans |
| `frozen/exactness_block_t1_20261125T031754` | 9 | 1.23 MB | The exactness records of revision 4525d405: random plans, static verifications, the census of multipliers, the registry of parameters and the SANA-FE runs |
| `frozen/gate_and_test_read_t1_20261109T230030` | 5 | 479 kB | The first evaluation on the test images: lock, in part, result and pairs |
| `frozen/gate_and_test_read_t1_20261124T231409` | 3 | 272 kB | The second evaluation on the test images: lock, in part, completion record and result |
| `frozen/latency_diag_t1_20261123T125524` | 9 | 255 kB | Our estimate at the points of the comparison with the simulator of CIMFlow |
| `frozen/n2_cl7_t1_20261107T093743` | 11 | 2.78 MB | The attention block on revision e5f6bb37 (Fig. S11, Table S44) |
| `frozen/n2d_keys_t1_20261120T183656` | 3 | 23.5 kB | The deployed difference of the attention block on revision 4525d405 |
| `frozen/provisional` | 1 | 279 B | An earlier figure record with the write endurance of SRAM cells, published in part |
| `frozen/routeb_budget_ladder_t1_20261120T183320` | 12 | 34.9 kB | Configurations and rows of the budget ladder of Fig. 7 |
| `frozen/routeb_layer_sharing_t1_20261120T183214` | 3 | 19.1 kB | Cost reports of the shared-kernel variant |
| `frozen/routeb_tint_supplement_t1_20261121T001425` | 105 | 22.1 MB | Configurations and results of the integer deployments of Table III, their tables and the record of the area against passes (Fig. 10(d)) |
| `frozen/w34_adc_sweep_t1_20261120T183547` | 11 | 298 kB | The ADC sweep of the CIFAR-100 ResNet-18 (Fig. S10) |
| `frozen/w38_imagenet_t1_20261120T224345` | 6 | 150 kB | The ImageNet deployments on NeuRRAM (Table III) |
| `hardware` | 3 | 104 kB | The readings of the first FPGA measurements, the derived keys and the expectations (Fig. S2) |
| `imagenet` | 1 | 11.8 kB | The ImageNet networks and the rule that selected them |
| `other` | 1 | 512 B | The FPGA execution record, published in part |
| `refinement/exploration_time` | 5 | 627 kB | The time of the search over 174 plans of ResNet-18 (Fig. 10(a) and (c), Table S42), with the protocol |
| `refinement/wrong_deployments` | 3 | 1.96 MB | Deployments of trained networks with one mapping rule switched off (Fig. 6(b) and (c), Table S13), with the protocol |
| `refinement/accepted_deployments` | 2 | 803 kB | The verdicts of the repaired verification on these deployments and the repeated detection test (Supplement Section S11) |
| `refinement/compiler_programs` | 4 | 209 kB | The omitted operators, the executions and the traces of the programs of PIMCOMP-NN and CIMFlow (Supplement Section S23, Table S9) |
| `refinement/best_schedules` | 10 | 4.59 MB | The best schedules with and without barrier elimination (Table IV, Fig. 11(a) and (b), Tables S20 to S28), with the protocol |
| `refinement/barrier_elimination` | 10 | 1.47 MB | Schedules with barrier elimination and without concurrent writes for the designs of the equal-area comparison, over buffer size, clock, write time and core count |
| `refinement/concurrent_writes` | 4 | 154 kB | The same designs with concurrent writes, and the 41 built deployments (Table S30) |
| `refinement/network_choice` | 16 | 981 kB | The networks for 242 cores in a single load and with reloading (Table V, Fig. 11(c), Tables S31 to S39), with both protocols |
| `refinement/barrier_time` | 2 | 856 kB | The first study of the barrier time, with one barrier after every pass. The paper does not print it |
| `refinement/cost_only_parameters` | 1 | 8.93 kB | The 50 cost-only parameters of the released toolchain (Section IV-A, Tables S2 and S3) |
| `refinement/plan_comparison` | 2 | 9.3 kB | The comparison of 307 recorded plans with two later revisions (Supplement Section S13) |
| `revision/classifier_deployments` | 4 | 747 kB | The deployments of the 78 classifiers (Section V-B, Fig. 8(a)) |
| `revision/core_budgets` | 2 | 116 kB | The marked core counts of Table III on revision 0ed6a390 |
| `revision/cost_analyses` | 10 | 859 kB | Further analyses of the costs: the chip constants, the DRAM traffic, the scenarios with eight added networks and the draws within one chip |
| `revision/dram_interface` | 1 | 182 kB | Version 2: designs on fewer cores with a DRAM port, and the barrier times. The supplement still prints the area of the port |
| `revision/dram_interface_169` | 2 | 17.5 kB | Version 2: the deployment on 169 cores |
| `revision/equal_area` | 8 | 2.04 MB | Version 2: the comparison at equal chip area with a barrier after every pass, its fronts and the draws of the constants. The paper still takes the chip and its area from it |
| `revision/equal_area_deployments` | 2 | 124 kB | Version 2: the twenty deployments of this comparison |
| `revision/estimate_checks` | 1 | 13.5 kB | The estimate against the simulator of CIMFlow (Supplement Section S24) |
| `revision/exploration` | 4 | 2.23 MB | The exploration (Figs. 10(b), 12(b) and S7, Table S41) |
| `revision/exploration_deployments` | 3 | 17.8 kB | The deployments behind the pretrained candidates of the exploration |
| `revision/figure_data` | 2 | 28.3 kB | The per-seed counts of Fig. S6, and one figure data file of version 1 |
| `revision/filling_networks` | 4 | 105 kB | The first eight networks shaped for the 242 cores (Table S31) |
| `revision/fpga_demonstration` | 6 | 331 kB | The pass-time formula, the selected design, and the predicted and measured runs on the FPGA |
| `revision/half_weights` | 1 | 20.7 kB | The first builds with cores for half of the weights |
| `revision/leak_tests` | 5 | 5.86 kB | The random deployments with a leak and the RTL simulation |
| `revision/leak_timing_adc` | 8 | 41.5 kB | LIF deployments against the network, streamed LIF with a leak and the 6-bit ADC (Tables S14 and S15) |
| `revision/multiplier_width` | 6 | 13.9 kB | PyramidNet-110 with 32-bit multipliers |
| `revision/multiplier_width_24_bits` | 5 | 7.91 kB | PyramidNet-110 with 24-bit multipliers |
| `revision/per_event_verification` | 3 | 88.8 kB | The verification on per-event cores and of the FPGA plans |
| `revision/priced_results` | 7 | 3.67 MB | Prices of the revision: published chips, design rules, attention block, regime map and the values derived from them |
| `revision/published_compilers` | 1 | 438 kB | PIMCOMP-NN and CIMFlow on the 80 classifiers |
| `revision/random_tests` | 3 | 80.5 kB | The randomized tests of Theorem 1 with their registry of parameters (Figs. 6(a) and S3) |
| `revision/static_verification` | 3 | 19.4 kB | What the static verification finds, and the comparison of 307 plans |
| `revision/third_evaluation` | 3 | 103 kB | The registration, the programs and the result of the third evaluation on the test images |
| `revision/throughput` | 2 | 56.6 kB | Version 2: the five planners with a barrier after every pass. Table S26 still prints the search with cuts inside layers |
| `revision/training_without_teacher` | 2 | 18 kB | The control without a teacher |
| `revision/write_error` | 3 | 106 kB | The accuracy under write error (Fig. 12(a), Table S16) |
| `revision/write_error_model` | 2 | 1.93 kB | The published errors of NeuRRAM and HERMES-64 as the study uses them |
| `tiers/fidelity` | 9 | 1.63 MB | Area estimates, the runs of the host pricing and the census tables of the FPGA cores |
| `tiers/paper_locks` | 9 | 49.1 kB | Derived values of printed numbers and the chip that would hold each multi-pass selection in one pass |
| `tiers/paper_t9` | 1 | 24.7 kB | The largest weight-to-capacity ratio without batching |
| `tiers/paper_v6` | 303 | 112 MB | Derived values, the rounding bound and the readings of the budget scenarios, one per named setting |

Fourteen records are published in part, and each begins with a field `_note` that says so:

- `records/13_geometry_study/plan_r5.json`
- `records/figures_v2/data/tab_prior.json`
- `records/frozen/gate_and_test_read_t1_20261109T230030/e2e/test_lock.json`
- `records/frozen/gate_and_test_read_t1_20261124T231409/e2e/test_read_644b4c3bc5d7/test_lock.json`
- `records/frozen/provisional/10_wave1/fig1/fig1_instance.json`
- `records/other/card_execution/hw_execution.json`
- `records/revision/fpga_demonstration/builds/data.json`
- `records/revision/fpga_demonstration/card_existing/data.json`
- `records/revision/fpga_demonstration/closed_loop/data.json`
- `records/revision/fpga_demonstration/large_network/data.json`
- `records/tiers/paper_locks/cut/cut_exhibit_place/derived/exhibit_values.json`
- `records/refinement/compiler_programs/cimflow_traces.json`
- `records/refinement/compiler_programs/data_flow.json`
- `records/refinement/compiler_programs/executions.json`

Six records join small files of one study in one file, and a field `about` in each says so:

- `records/revision/classifier_deployments/classifier_rows.json`
- `records/revision/multiplier_width/multiplier_width_64_images.json`
- `records/revision/per_event_verification/fpga_verdicts.json`
- `records/revision/static_verification/plans_compared.json`
- `records/refinement/wrong_deployments/rows.json`
- `records/refinement/accepted_deployments/verdicts.json`

## Protocols in Trimmed Form

The ten protocols and amendments under `records/refinement/` have neutral paths and names, and a line under each title says so.
These six also lost text:

- `exploration_time/PROTOCOL.md`: the section on the computers that we used, with a trial of the number of processes per computer. Supplement Section S36 names the processor and the number of processes.
- `exploration_time/AMENDMENT1.md`: the names of the computers that we used.
- `best_schedules/AMENDMENTS.md`: remarks on our working process.
- `network_choice/PROTOCOL.md`: the list of the digests of our working files, and the limits on memory and processors for a training run.
- `network_choice/PROTOCOL2.md`: the list of the digests of our working files.
- `network_choice/PROTOCOL2_AMENDMENT1.md`: a remark on our working process.

No question, plan or criterion was removed or changed.
The protocols quote numbers of sections and tables of earlier drafts of the paper.

## Records Not in the Zip

A reader of the paper or of our notes might look for these records.

- **Datasets.** CIFAR-100, CIFAR-10, MNIST and ImageNet are the work of their authors and available from them. They and our lists of ImageNet files stay out. A deployment record names the digest of the split that it read, and `records/06_build/screen_v42/val_split_e01.json` gives the indices of the CIFAR-100 development split.
- **Test images.** The zip holds counts only. The labels of the test images and the predictions per image stay out.
- **Trained weights and checkpoints.** A record names a checkpoint by its digest.
- **Built programs, outputs and logs.** They are large, and no printed number reads them directly.
- **The two protocols of the compiler comparison** (Section V-D) and the protocol of the executed programs. They hold our working notes on the source code of the two compilers. Supplement Section S23 describes the protocols, and `records/revision/published_compilers/results.json` holds every count of the second one of the comparison. The runs of the first protocol stay out with it.
- **Lists and prices of single plans.** The searches behind Sections VI-B and VI-C priced many plans. The zip holds the chosen plans, the curves and the counts, but not every priced plan.
- **The scripts of our FPGA host** and the logs of the FPGA runs. They hold settings of our machines.
- **Pages of other authors' papers.** For a value from the literature, the index names the publication and page.
- **Records with internal notes.** Where a record that a printed number reads held an internal note or the name of a machine, that text is replaced, or the record is published in part. Other records with such text stay out. The figure data files under `figures/data/` hold every value that the figures draw from them.
- **Scripts.** They are in the source, under `artifact/experiments/` and `artifact/figures/`. The toolchain is the rest of this repository.

The authors can be asked for the material of this list that is our own.
The records zip is under the MIT license of the repository, like the rest of this folder.
