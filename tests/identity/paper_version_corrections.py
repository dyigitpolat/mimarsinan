"""The corrections since the paper version that change a priced figure, applied to the paper version's own run of the
identity tests (``--paper-version``) and never to the branch's. Every field is then compared byte for byte: a corrected
figure with the paper version's own law on the corrected input, every other one as it is."""

from __future__ import annotations

import dataclasses


def _without_cores(row):
    empty = {name: () for name in ("core_extents", "core_types", "producer_core_cells") if getattr(row, name) is not None}
    return dataclasses.replace(row, core_cells=(), marks=frozenset(), core_sign_rows=(), core_entries=(), dark=frozenset(),
                               operand_only_cores=frozenset(), producer_cells=0, producer_cores=frozenset(), **empty)


def loading_passes_alone() -> None:
    """The first load (``latency_load_s``, ``energy_load_mj``, ``energy_static_load_mj``) counted the cores of every
    pass. A pass that is resident as a whole, after another pass of its segment, runs on loaded cores: it keeps its place
    in the load's census (the pass boundaries name positions) and holds no core there. The period's census is not
    touched."""
    from mimarsinan.deployment_record.quantities.planes import loads

    original = loads.load_census

    def load_census(passes, platform, *, every_core, **kwargs):
        if every_core and passes is not None:
            begun: set = set()
            rows = []
            for row in passes.rows:
                rows.append(_without_cores(row) if row.resident and row.segment_index in begun else row)
                begun.add(row.segment_index)
            passes = dataclasses.replace(passes, rows=tuple(rows))
        return original(passes, platform, every_core=every_core, **kwargs)

    loads.load_census = load_census


def correct_the_paper_version() -> None:
    loading_passes_alone()
