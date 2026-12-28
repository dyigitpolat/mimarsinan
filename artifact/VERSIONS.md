# Toolchain Revisions

Supplement Section S11 names the revisions of our toolchain MimarSinan behind the results of the paper.
This file gives the full commit of each one in the repository https://github.com/dyigitpolat/mimarsinan, says how to check it out, and gives the versions of the other tools that we ran.

## The Released Toolchain

The released toolchain is revision 961ea346 with later fixes that do not change a reported result.

| Item | Commit |
|---|---|
| Head of the released toolchain | `PLACEHOLDER-HEAD-OF-RW-FINAL-AFTER-ITS-MERGE` |

## Revisions by Result

| Revision | What the paper reports from it |
|---|---|
| `961ea346` | The third evaluation on the test images, the verification of deployments on per-event cores and of the FPGA plans for every input, the static verification that finds switched-off conditions, and the deployment of RegNetX-8GF |
| `a0287d8b`, a part of 961ea346 | The accuracy under write error (Section VI-C, Fig. 12(a)) |
| `d8c72cbb`, a part of 961ea346 | PyramidNet-110 with 32-bit output multipliers on the development split |
| `267ad48e`, a part of 961ea346 | DenseNet-BC and PyramidNet-110 on the development split, the latter with 24-bit output multipliers |
| `0ed6a390` | The marked core counts of Table III, the random tests of Fig. 6, the deployments of the ImageNet classifiers, the comparison at equal chip area, the design rules and the estimates of published chips |
| `8239833f` | The exploration of Fig. 10 and the throughput comparison of Table IV. For every network of these runs, revision 0ed6a390 gives the same plans |
| `4525d405` | The second evaluation on the test images, the deployments of Table III on the development split except those of DenseNet-BC and PyramidNet-110, the random plans of Fig. 6(a), the ADC grids and the area estimates |
| `e5f6bb37` | The first evaluation on the test images, the conversion test and the tests of core geometry |

The FPGA ran programs from builds before revision 0ed6a390.
The programs of the first timing model are byte-identical to those of revision e5f6bb37. For the other runs, revision 961ea346 verifies every plan for every input, and the configuration words are equal.

Some records name revision 4525d405 by a digest of its source, `644b4c3bc5d7`. That digest is not a commit.

## Full Hashes

| Revision | Full hash | nevresim at this revision |
|---|---|---|
| `961ea346` | `961ea3466ac2524ef5822edd81402f9a54dc3a86` | submodule at `928193f` |
| `a0287d8b` | `a0287d8ba1d58735dbd2aa999bc764fdbca0141f` | submodule at `928193f` |
| `d8c72cbb` | `d8c72cbbdd1b822f3cc18bb53d8bb64a970eff11` | submodule at `928193f` |
| `267ad48e` | `267ad48e90d044039ac49d3f45cb75652c8c3770` | submodule at `928193f` |
| `0ed6a390` | `0ed6a3907ed0a0133870fe251fc02768fea5ea16` | submodule at `928193f` |
| `8239833f` | `8239833f3139d379c15ea3b03f6edba6aec7dc52` | submodule at `928193f` |
| `4525d405` | `4525d4057cf999e9bbae4c96a1821119e9b58dca` | part of the tree as plain files |
| `e5f6bb37` | `e5f6bb37d6285c6ac218d2558682a7e84fcb4c84` | submodule at `5de880d` |

nevresim is our cycle-level simulator in the repository https://github.com/dyigitpolat/nevresim.
The full hashes of its two commits are `928193fa758d6f2daffe8bba0c043dc82622a05e` and `5de880dc4328e0636a7510b4236d5dceb7b1c8aa`.
The files of `928193f` are byte for byte the plain files of revision 4525d405.

## Checking Out a Revision

The released toolchain contains every revision of the table as an ancestor, so one clone holds them all:

    git clone https://github.com/dyigitpolat/mimarsinan.git
    cd mimarsinan
    git checkout 961ea346
    git submodule update --init nevresim

Revision 4525d405 does not need the last command.
Branch `tcad` adds this folder `artifact/` above the toolchain.

## Version 1 of This File

The submitted version of the paper called revision 4525d405 the patched release and revision e5f6bb37 the release.
It also named commit `92d90e2c` for layer replication with a batch pipeline, and commit `c9131188` for a part of its deployment table.
Both are ancestors of the released toolchain, and the revised paper replaces their results by those of the table above.

## Other Tools

| Tool | Version | Public home | Use in the paper |
|---|---|---|---|
| PIMCOMP-NN | commit `0cfbfa55cca22fcfebdb8dcfc75420dcbbbbdf77` | https://github.com/sunxt99/PIMCOMP-NN | Compiler comparison in its batch mode and its element mode (Section V-D) |
| CIMFlow | commit `67f3da07` | Qi et al., DAC 2025 | Compiler comparison and simulator (Section V-D) |
| SANA-FE | version 2.1.1, the optional extra `sanafe` in `pyproject.toml` | Boyle et al., IEEE TCAD | Simulator of synchronized TTFS (Section V-B) |
| ODIN | commit `1781931` of https://github.com/ChFrenkel/ODIN | Frenkel et al. | The published FPGA core, copied into `hw/vendor/odin` under its own license (see `NOTICE`) |
| sciviz | commit `945c459ad2eef830d9f4468ad6eae068cee94ebf` | https://github.com/dyigitpolat/sciviz | The diagram library of our figure scripts |
