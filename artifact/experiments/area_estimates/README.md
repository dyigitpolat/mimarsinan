# Area Estimates against Published Chips and Passes

## What the Paper Reports

Section III-D gives the area model.
Section V-E (Published chips) and Fig. 9(c) compare area estimates of ten chips, cores and macros with their published areas, each estimate without the published total area or breakdown of its own chip.
Supplement Section S18 gives the counts, and Fig. S1 the published and the estimated area by component.
It also states that the share of the area model for digital spiking cores is a fitted mean over five chips, refitted without each chip that it estimates.
Section VI-A (Cost at equal accuracy) and Fig. 10(d) give the area of ResNet-18 against the passes. Supplement Section S18 adds the area on the chip of the network comparison and the passes of DenseNet-BC.
The ratio to a chip that holds each weight once comes from the priced results of the revision.

## Setup

- Chips with a published area: those cited in Supplement Section S18. For each chip, the published area, the estimate, their ratio and the place of the value in its source paper are in `fig_area_unit_r2.json`, field `parity` (entries `published_mm2`, `estimate_mm2`, `ratio` and `published_source`).
- Published figures: the area model reads its published areas and breakdowns from the toolchain itself, each with its source and the quoted passage, in `src/mimarsinan/deployment_record/platform_physics/area_rule/data/evidence/published_figures.json` and `published_points.json` beside it.
- Rejected chips: the area model rejects Loihi 2 and IMAGINE (Supplement Section S18). The share fit keeps TrueNorth, ODIN, MorphIC, ReckOn and Loihi and drops Loihi 2 by name (`fig_area_unit_data_r2.json`, fields `share_fit/kept` and `share_fit/dropped`).
- SRAM arrays: compared on TrueNorth, ODIN, MorphIC, IMAGINE and CAP-RAM (`fig_area_unit_data_r2.json`, field `arrays/sram_labels`).
- Area against passes: the explored deployments of ResNet-18, DenseNet-BC and other networks on the generic SRAM description of Table S8 (the record on revision 4525d405, field `facts/ladder`, one entry per network with its `label`).
- Toolchain: revision 4525d405. The records name it by a digest of its source, `644b4c3bc5d7`, which appears in the folder `w9_paper_644b4c3bc5d7`. `artifact/VERSIONS.md` gives its commit.

## How It Was Run

The area model is part of the toolchain. At revision 4525d405 it lives in the toolchain repository under `src/mimarsinan/deployment_record/platform_physics/area_rule/` (`rule.py` holds the core equation, `pricing.py` and `typerule.py` the pricing of a deployment record), and `src/mimarsinan/deployment_record/quantities/from_record.py` reads a deployment record. We do not copy them here.

1. `scripts/w9/e01_configs.py` collects the explored configurations (target, network, budget, cores, passes and weight bits) from the exploration's records.
2. `scripts/w9/p01_price.py` prices each chip description and each deployment record through the toolchain's area functions.
3. `scripts/w9/p02_unit.py` computes the leave-one-out estimates, the share fit and the array comparison from the toolchain's published figures and writes `unit_facts.json`. `scripts/w9/c01_side.py` adds side readings of the explored rows.
4. A build script assembles the figure record and its data file, copying every value by its field and checking it, and `scripts/w9_r2/displays.py` holds the rule by which a value is printed. The same build on revision 4525d405 wrote the records under `w9_paper_644b4c3bc5d7/k02/`. The build script is not published, since it holds internal working notes.
5. `artifact/figures/README.md` names the scripts and data files that draw Fig. 9(c), Fig. 10(d) and Fig. S1.

The scripts take their input and output paths on the command line, and the build script loads `scripts/w9_r2/displays.py` by its path.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/tiers/fidelity/uarea/build_r6/w9_r2/fig_area_unit_r2.json` | the record of the area estimates with its facts and the comparison per chip | `areaindep`, `areaarraychips`, `areaownsram`, `areaarraynv`, `areanspiking` |
| `records/tiers/fidelity/uarea/build_r6/w9_r2/fig_area_unit_data_r2.json` | headline counts, factors and the print bounds | `areaworst`, `areastrict`, `text_main_area_chips`, `areaownpriced`, `areastrictpriced`, `areaarrays` |
| `records/frozen/routeb_tint_supplement_t1_20261121T001425/tiers/fidelity/uarea/build_r6/w9_paper_644b4c3bc5d7/k02/fig_area_unit_r2.json` | the same record on revision 4525d405, the copy that the index of printed numbers cites for the area against the passes | `arearesident`, `arealow`, `arealowpasses`, `text_main_area_fall`, `text_area_single_pass_cores`, `areapick`, `areadensepasses`, `areadenseflat` and 2 more |
| `records/tiers/fidelity/uarea/build_r6/w9_paper_644b4c3bc5d7/k02/fig_area_unit_data_r2.json` | the data file of the record above | none |
| `records/tiers/fidelity/uarea/build_r6/w9/unit_facts.json` | the area model's figures per chip | none |
| `records/revision/priced_results/out_rc3/slots.json` | the printed values of the priced results, among them the chip that holds each weight once and the speed of the plan with pass sharing | `onecopyshare`, `onecopyratio`, `onecopyarea`, `sharedspeed`, `onecopytime`, `text_sch_gain_from_80` |

## How to Read the Records

In `fig_area_unit_data_r2.json`, `a_headline` holds the leave-one-out comparison (`n_priced`, `own_unit_priced`, `independent`, and `strict_unit` for the estimates made with other papers' areas).
`print_bounds/<key>` gives each printed value with the reading it rounds.
`arrays` compares the array group of each chip's stack, estimate over published.
In `fig_area_unit_r2.json`, `parity` holds one entry per chip, `facts/share_fit` the share fit and `facts/ladder/<row>` each network's area and passes per budget: `resident` is the single-pass deployment, `executed/<budget>` a multi-pass one.
Ratios are estimate over published area.
A record's `sources` field names the files it was built from by their places in the records zip, and the table of published areas it names is not in the zip (see below).

## Not Included

The table of published areas from which the figure record was built is not in the public copy, because it points to page images of other authors' papers. The toolchain's published figures and the field `parity` give every published value with its source.
The build script of the figure record is not published, as it holds internal working notes. The shell wrappers that ran these scripts are not published, as they hold settings of our machines.
The authors can be asked for either.
