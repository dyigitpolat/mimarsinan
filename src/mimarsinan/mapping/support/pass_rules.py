"""Which passes of a segment run resident, the sync barriers they cost and the shape-only residency passes."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
from mimarsinan.mapping.layout.layout_types import (
    LayoutHardCoreType,
    LayoutSoftCoreSpec,
)
from mimarsinan.mapping.support.schedule.bank_clustered_law import (
    BankInstance,
    compose_bank_clustered_passes,
)


def resident_passes(pass_count: int, *, policy_applied: bool) -> Tuple[bool, ...]:
    """Which passes of ONE segment execute on already-programmed weights.

    The residency composition streams one shared bank over its passes: pass 0 programs the banks and every later pass
    places a SUBSET of the same (bank, region) geometry — verified core-by-core in ``mark_bank_residency`` — so it sends
    no weight payload and pays no per-core programming. Any other composition (the capacity split) places different
    weights each pass and reprograms all of them. Core INIT is not credited either way: a pass resets its cores' neuron
    state whether or not the weights stayed.
    """
    return tuple(bool(policy_applied) and index > 0 for index in range(int(pass_count)))


def compute_schedule_sync_count(per_segment_passes: Dict[int, int]) -> int:
    """Sync barriers from scheduled passes: a segment with N passes needs N-1 barriers."""
    return sum(max(n - 1, 0) for n in per_segment_passes.values())


def _has_intra_segment_dependency(softcores: Sequence[LayoutSoftCoreSpec]) -> bool:
    """True when the segment's cores are not all at one latency level.

    Latency is the longest path of NEURAL nodes feeding a core, so a consumer of another core in this segment strictly
    exceeds it. Equal tags therefore prove independence; unequal tags are treated as a dependency (conservative: a
    branchy graph could differ without one, and then the capacity path answers — the same answer as before this policy
    existed).
    """
    tags = {0 if sc.latency_tag is None else int(sc.latency_tag) for sc in softcores}
    return len(tags) > 1


def bank_clustered_layout_passes(
    softcores: Sequence[LayoutSoftCoreSpec],
    core_types: Sequence[LayoutHardCoreType],
    *,
    max_schedule_passes: int,
) -> "Optional[List[List[LayoutSoftCoreSpec]]]":
    """Residency passes over shape-only specs, or ``None`` when inapplicable.

    Applicability with the facts a spec carries: every core must read a shared bank (``bank_id``), and the segment must
    hold no intra-segment dependency.

    CONSERVATISM (stated, because it is a real asymmetry): an instance is sized by the spec's own ``input_count``/
    ``output_count``, which a layout walk records BEFORE elimination, while the builder sizes it post-compaction
    (``compacted_core_extent``). The shape-only extent is therefore >= the deployed one, so this side can only DECLINE a
    segment the builder would have composed — never claim residency the hardware cannot hold. A caller holding the real
    cores can pre-shrink the specs (``spec_at_compacted_extent``); the two sides then coincide exactly.
    """
    if not softcores:
        return None
    if any(sc.bank_id is None for sc in softcores):
        return None
    if _has_intra_segment_dependency(softcores):
        return None

    instances = [BankInstance(bank_id=int(sc.bank_id or 0), axons=int(sc.input_count), neurons=int(sc.output_count))
                 for sc in softcores]
    cores_config = [{"max_axons": ct.max_axons, "max_neurons": ct.max_neurons, "count": ct.count} for ct in core_types]
    chunks = compose_bank_clustered_passes(instances, cores_config, max_schedule_passes=max_schedule_passes)
    if chunks is None:
        return None
    return [[softcores[index] for index in chunk] for chunk in chunks]
