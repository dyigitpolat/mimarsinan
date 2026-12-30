# Details on the Budget Study

These two passages complete Supplement Section S38, the budget study under the system cost model. They stood in an earlier version of the paper, and we keep them here word for word, with every value as it was printed. After each passage we name the record and the field of every number in it. Record paths are paths inside the records archive of the release.

In these passages, "the evidence bundle" means the folder `artifact/` of this repository together with the records archive of the release, and a tile is a core of the system cost model.

## Selection Threshold on Five-Seed Mean Accuracies

It followed the sentence that no selection changes below the nominal point, in the paragraph on sensitivity.

> On five-seed mean accuracies, the loose batch-1 cell's lowest value changing selection moves from 98.4 µW to 184 µW per tile.

| Printed | Record | Field |
|---|---|---|
| five | `records/06_build/headline_v46_pairs/r3_nominal/selections_r3.json` | cells/R1'/selected/trained_s1_to_s5 (seeds 1 to 5) |
| 1 | `records/06_build/headline_v46_pairs/r3_nominal/selections_r3.json` | cells/R1'/words |
| 98.4 µW | `records/tiers/paper_v6/fix5/study_build/reread/keys.json` | keys, entry named thtileronep, value |
| 98.4 µW | `records/tiers/paper_v6/fix5/study_build/reread/out/thresh/p_tile_up.json` | bisected/cell R1'/threshold |
| 184 µW | `records/tiers/paper_v6/fix5/study_build/reread/out/thresh/p_tile_up.json` | bisected/cell R1' mean/threshold |

## Router Cycle, Tile Placement and Values Carried over the Mesh

It followed the sentence that costs growing with chip size raise energy-budget gains, in the paragraph on sensitivity.

> So with a slower on-chip network under this placement, three of the four gains rise and none falls (router cycles of 1 ns to 8 ns, the evidence bundle). Placing tiles active at once on different routers cuts the batch-1 reference design's energy at 4 ns from 1.37 to 1.14 times its nominal value, but this toolchain version places tiles sequentially. At a router cycle of 4 ns, carrying values between passes over the mesh gives the tight batch-1 cell 5.60 pp, against 4.42 pp when they bypass it.

| Printed | Record | Field |
|---|---|---|
| three of the four | `records/tiers/paper_v6/final/audit_fix/keys/derived_values.json` | study/hopraises/value and study/hopraises/of |
| none | `records/tiers/paper_v6/final/audit_fix2/keys/derived_values.json` | study/hopfalls/value |
| 1 ns | `records/tiers/paper_v6/fix5/study_build/reread/keys.json` | keys, entry named hopnsone, value |
| 8 ns | `records/tiers/paper_v6/fix5/study_build/reread/keys.json` | keys, entry named hopnseight, value |
| 1 | `records/06_build/headline_v46_pairs/r3_nominal/selections_r3.json` | cells/R1'/words |
| 4 ns | `records/tiers/paper_v6/fix5/study_build/reread/keys.json` | keys, entry named hopnsfour, value |
| 1.37 | `records/tiers/paper_v6/fix5/p0/keys/derived_values.json` | placement/placefillfour/value |
| 1.14 | `records/tiers/paper_v6/fix5/p0/keys/derived_values.json` | placement/placeawarefour/value |
| 5.60 pp | `records/tiers/paper_v6/fix5/study_build/reread/keys.json` | keys, entry named carrymesha, value |
| 4.42 pp | `records/tiers/paper_v6/fix5/study_build/reread/keys.json` | keys, entry named carryoncea, value |
