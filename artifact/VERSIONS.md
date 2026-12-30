# Toolchain Revisions

Supplement Section S13 names the revisions of our toolchain MimarSinan behind the results of the paper.
This file gives the full commit of each one in the repository https://github.com/dyigitpolat/mimarsinan, says how to check it out, and gives the versions of the other tools that we ran.

## The Released Toolchain

The released toolchain is the newest revision of the list below. Its later changes do not change an earlier result: with barrier elimination and concurrent writes switched off, it gives the recorded plans again.

| Item | Commit |
|---|---|
| Head of the released toolchain | `c1bfcd4e60886f2e6e1ed712a9f4f5ee509c800e` |

## Revisions by Result

| Revision | What the paper reports from it |
|---|---|
| `c1bfcd4e` | 24 of the 41 built deployments of the networks on 242 cores (Section VI-C, Table S30). It verifies the order of all writes on a core and gives the same plans as 277753bd |
| `277753bd` | The times and energies of all schedules with concurrent writes (most values of Tables IV and V and of Fig. 11), and two of the 41 built deployments |
| `870b0bc1` | The repeated detection test and the acceptance of all 502 correct deployments (Section V-B, Supplement Sections S11 and S27) |
| `4f90ac02` | The schedules with barrier elimination and without concurrent writes, and 15 of the 41 built deployments |
| `b729db36` | The deployments of trained networks with one mapping rule switched off (Fig. 6(b) and (c)), and the comparison of 307 recorded plans |
| `961ea346` | The third evaluation on the test images, the verification of deployments on per-event cores and of the FPGA plans for every input, the time of the search (Fig. 10(a) and (c)), and the deployment of RegNetX-8GF |
| `a0287d8b`, a part of 961ea346 | The accuracy under write error (Section VI-D, Fig. 12(a)) |
| `d8c72cbb`, a part of 961ea346 | PyramidNet-110 with 32-bit output multipliers on the development split |
| `267ad48e`, a part of 961ea346 | DenseNet-BC and PyramidNet-110 on the development split, the latter with 24-bit output multipliers |
| `0ed6a390` | The marked core counts of Table III, the random tests of Fig. S3, the deployments of the ImageNet classifiers and the estimates of published chips. Version 2 of the paper also took its comparison at equal chip area and its design rules from it |
| `8239833f` | The exploration of Figs. 10(b) and S7, and the schedules of the planner of COMPASS with cuts inside layers (Table S26). For every network of these runs, revision 0ed6a390 gives the same plans |
| `4525d405` | The second evaluation on the test images, the deployments of Table III on the development split except those of DenseNet-BC and PyramidNet-110, the random plans of Fig. 6(a), the ADC grids and the area estimates |
| `e5f6bb37` | The first evaluation on the test images, the conversion test and the tests of core geometry |

Layer replication and the batch pipeline are part of all revisions from 8239833f on.

The FPGA ran programs from builds before revision 0ed6a390.
The programs of the first timing model are byte-identical to those of revision e5f6bb37. For the other runs, revision 961ea346 verifies every plan for every input, and the configuration words are equal.

Some records name revision 4525d405 by a digest of its source, `644b4c3bc5d7`. That digest is not a commit.

## Full Hashes

| Revision | Full hash | nevresim at this revision |
|---|---|---|
| `c1bfcd4e` | `c1bfcd4e60886f2e6e1ed712a9f4f5ee509c800e` | submodule at `928193f` |
| `277753bd` | `277753bdaf118bfc85110e66c91167633cfce8ac` | submodule at `928193f` |
| `870b0bc1` | `870b0bc12e1a3c7f3bc9febbdb7dd4a51b3867af` | submodule at `928193f` |
| `4f90ac02` | `4f90ac022e48e3a7e42f93deb940c2158bfdf733` | submodule at `928193f` |
| `b729db36` | `b729db36df5f39e1fa86340a254e6036eee6b5c5` | submodule at `928193f` |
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
    git checkout c1bfcd4e
    git submodule update --init nevresim

Revision 4525d405 does not need the last command.
Branch `tcad` adds this folder `artifact/` above the toolchain.

## Earlier Versions of This File

The revised version of the paper named commit `b729db36` as the released toolchain.
The submitted version of the paper called revision 4525d405 the patched release and revision e5f6bb37 the release.
It also named commit `92d90e2c` for layer replication with a batch pipeline, and commit `c9131188` for a part of its deployment table.
Both are ancestors of the released toolchain, and the present paper replaces their results by those of the table above.

## Other Tools

| Tool | Version | Public home | Use in the paper |
|---|---|---|---|
| PIMCOMP-NN | commit `0cfbfa55cca22fcfebdb8dcfc75420dcbbbbdf77` | https://github.com/sunxt99/PIMCOMP-NN | Compiler comparison in its default batch mode and its element mode (Section V-D) |
| CIMFlow | commit `67f3da07` | Qi et al., DAC 2025 | Compiler comparison (Section V-D) and simulator (Section V-E) |
| SANA-FE | version 2.1.1, the optional extra `sanafe` in `pyproject.toml` | Boyle et al., IEEE TCAD | Simulator of synchronized TTFS (Section V-B) |
| ODIN | commit `1781931` of https://github.com/ChFrenkel/ODIN | Frenkel et al. | The published FPGA core, copied into `hw/vendor/odin` under its own license (see `NOTICE`) |
| sciviz | commit `945c459ad2eef830d9f4468ad6eae068cee94ebf` | https://github.com/dyigitpolat/sciviz | The diagram library of our figure scripts |
