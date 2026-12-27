"""The declared conversion groups of a chip: how many rows of a tile one conversion sums (``readout_law.conversion_rows``).

A core converts the sum of its own rows. Where the converter holds that sum exactly, the partial sums of a split fan-in
add up exactly, however the fan-in is cut. A narrower converter rounds each group, so the groups change the outputs:
they are a computation parameter, and every core type must keep them.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional

CONVERSION_ROWS = "conversion_rows"


def declared_conversion_rows(platform: Mapping[str, Any]) -> Optional[int]:
    """The rows one conversion sums, as the platform's readout law declares them (None: undeclared)."""
    law = platform.get("readout_law")
    value = law.get(CONVERSION_ROWS) if isinstance(law, Mapping) else None
    return None if value is None else int(value)


def conversion_row_errors(platform: Mapping[str, Any]) -> List[str]:
    """Why declared conversion groups refuse at both doors, else []: a core type whose rows are not exactly one group.
    A core of fewer rows would change the groups. A core of more rows converts several times per read, which neither the
    packer nor the cost model states."""
    rows, cores = declared_conversion_rows(platform), platform.get("cores")
    if rows is None or not isinstance(cores, (list, tuple)):
        return []
    return [f"readout_law.{CONVERSION_ROWS} {rows}: cores[{i}] has max_axons {core['max_axons']}. One conversion sums "
            "the rows of one core, so every core type needs that many rows"
            for i, core in enumerate(cores)
            if isinstance(core, Mapping) and core.get("max_axons") is not None and int(core["max_axons"]) != rows]
