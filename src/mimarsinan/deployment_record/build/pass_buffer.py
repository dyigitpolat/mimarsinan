"""The declared pass-buffer ceiling (``pass_buffer_capacity_bytes``), enforced on a mapped program."""

from __future__ import annotations

from typing import Any, Mapping

from mimarsinan.deployment_record.build.pass_carry import carry_record_from_mapping
from mimarsinan.deployment_record.quantities.planes.live_carry import peak_live_bytes


def enforce_declared_buffer_capacity(
    hybrid_mapping: Any, timesteps: Any, transfer: Any, capacity_bytes: Any, platform: Mapping[str, Any],
) -> None:
    """[B] The declared pass-buffer ceiling, enforced at MAPPING time.

    ``pass_buffer_capacity_bytes`` <= 0 (or None) means undeclared — no gate.
    A program whose worst pass boundary keeps more live bytes, sized in the domain
    ``platform`` names (``peak_live_bytes``), than it declares refuses BEFORE any
    simulation runs, naming both numbers. The required buffer itself stays a reported
    metric (the record axes); this ceiling is opt-in and never a search axis.
    """
    capacity = int(capacity_bytes or 0)
    if capacity <= 0:
        return
    record = carry_record_from_mapping(hybrid_mapping, timesteps, transfer)
    if record is None:
        return
    need, what = peak_live_bytes(record.to_dict(), record.timesteps, platform)
    if need is None:
        raise ValueError(f"the scheduled program's fit in pass_buffer_capacity_bytes={capacity} is not decided: {what}")
    if need > capacity:
        raise ValueError(
            f"the scheduled program's worst pass boundary needs "
            f"{need} B ({what}) but the platform "
            f"declares pass_buffer_capacity_bytes={capacity}; loosen the "
            f"schedule (fewer passes / smaller cuts) or declare the buffer "
            f"the chip actually has"
        )
