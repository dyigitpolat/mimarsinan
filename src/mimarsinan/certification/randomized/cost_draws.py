"""The code-level cost-only draws: the registry's cost_only set, partitioned, drawn field by field."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.config_schema.registry import REGISTRY
from mimarsinan.config_schema.registry.decision_classes import COST_ONLY
from mimarsinan.config_schema.registry.value_schema import judge_declaration, nested_schemas, value_errors
from mimarsinan.mapping.platform.platform_constraints import PER_AXON, SIGN_GRANULARITY_FIELD
from mimarsinan.mapping.support.period_census import RESIDENCY_STEP_RULES, STEP_INDEX

#: Cost-only paths whose value changes the deployed program, drawn by the code-level runner.
PROGRAM_CHANGING: Tuple[str, ...] = (
    "allow_coalescing", "allow_neuron_splitting", "allow_scheduling", "max_schedule_passes",
    "cores.count", "cores.max_axons", "cores.max_neurons", "core_value_granularity",
    "residency_plan.step", "residency_plan.index", f"cores.{SIGN_GRANULARITY_FIELD}",
)
#: Flat geometry keys the resolver derives from ``cores``; drawn through the core-type fields only.
DERIVED_GEOMETRY: Tuple[str, ...] = ("max_axons", "max_neurons")
#: Optional keys drawn through their fields, never as whole keys: each is present or absent (absent is the
#: toolchain's default program) and set only where the registry's relevance holds (``settled``). G5's executed
#: residency plan (its step changes the pass partition and the pinned set), drawn from CL1 on the integrated tree.
DRAWN_BY_FIELDS: Tuple[str, ...] = ("residency_plan",)
#: Program-changing, not drawn on this tree: W02's position multiplexing (added after the declared draw space;
#: certified at atol 0 by its own suite). A later CL1 round draws it (the pack unit's follow-up P5). [U-F4] Its
#: pipelined form likewise (certified at atol 0 by its own suite); [U-L2] and its banked reduction cores; and its
#: per-layer mask ``multiplexed_layers`` (certified at atol 0 by its own suite); [thru:k] and its layer copies' two
#: keys, [thru:w2] and its batch pipeline (drawn by the throughput branch's own arm, PL/thru/design.md (d)); the barriers
#: its passes share (``products_per_barrier``, certified at atol 0 by its own suite); and the cut of a kernel no pass holds (``split_wide_layers``, certified at atol 0 by its own suite).
DEFERRED: Tuple[str, ...] = ("position_multiplexing", "pipelined_multiplexing", "reduction_core_banks",
                             "multiplexed_layers", "layer_replication", "wavefront_group_cores",
                             "batch_pipeline_slots", "layer_copies", "wavefront_group_ends", "split_wide_layers",
                             "products_per_barrier", "unshared_layers_share_passes", "group_serves_batch",
                             "write_bytes_beside_pass", "transfer_bytes_beside_pass")
#: Why each deferred key (by its root) is not drawn.
DEFERRED_REASONS: Mapping[str, str] = {
    "position_multiplexing": "W02's decision, added after the declared draw space; not drawn on this tree (a later "
                             "CL1 round draws it, the pack unit's follow-up P5)",
    "pipelined_multiplexing": "U-F4's decision (position multiplexing's pipelined form), added after the declared draw "
                              "space; not drawn on this tree (drawn with position_multiplexing by a later CL1 round)",
    "reduction_core_banks": "U-L2's decision (a pool lane's banked reduction cores under position multiplexing), added "
                            "after the declared draw space; not drawn on this tree (drawn with position_multiplexing "
                            "by a later CL1 round)",
    "multiplexed_layers": "the per-layer mask of position multiplexing (which banks share one copy), added after the "
                          "declared draw space; not drawn on this tree (drawn with position_multiplexing by a later "
                          "CL1 round)",
    "layer_replication": "the throughput branch's layer copies of pipelined multiplexing's wavefront groups, added "
                         "after the declared draw space; not drawn on this tree (drawn with pipelined_multiplexing by "
                         "the branch's own randomized arm)",
    "wavefront_group_cores": "the throughput branch's limit on the cores one copy of a wavefront group takes under "
                             "layer_replication, added after the declared draw space; not drawn on this tree (drawn "
                             "with layer_replication by the branch's own randomized arm)",
    "batch_pipeline_slots": "the throughput branch's batch pipeline (B inputs per run sharing the wavefront groups' "
                            "passes), added after the declared draw space; not drawn on this tree (drawn with "
                            "pipelined_multiplexing by the branch's own randomized arm)",
    "layer_copies": "the layer copies' allocation, allotment and stationary layers, added after the declared draw "
                    "space; not drawn here (drawn with pipelined_multiplexing by the partition's randomized arm)",
    "wavefront_group_ends": "the partition into wavefront groups stated as data, added after the declared draw space; "
                            "not drawn here (drawn with pipelined_multiplexing by the partition's randomized arm)",
    "split_wide_layers": "the cut of a kernel no pass holds, added after the declared draw space; not drawn on this "
                         "tree, whose instances hold linear layers alone (certified at atol 0 by its own suite)",
    "products_per_barrier": "the products of a core between two barriers, added after the declared draw space; not "
                            "drawn on this tree (certified at atol 0 by its own suite)",
    "unshared_layers_share_passes": "whether a layer of one instance joins the wavefront groups, added after the declared "
                                    "draw space; not drawn on this tree (certified at atol 0 by its own suite)",
    "group_serves_batch": "the order of a batch's runs over the loads, added after the declared draw space; not drawn on "
                          "this tree (certified at atol 0 by its own suite)",
    "write_bytes_beside_pass": "the weights written beside a pass, added after the declared draw space; not drawn on this "
                               "tree (certified at atol 0 by its own suite)",
    "transfer_bytes_beside_pass": "the carried values moved beside a pass, added after the declared draw space; not drawn "
                                  "on this tree (certified at atol 0 by its own suite)",
}
#: Cost-only paths no program reads: pricing constants, the priced floorplan, the write law, the lane block
#: (W08: its constants and lane count price the lane rows only) and the event census's sample count (U-S: a
#: measurement of the built program, run after Hard Core Mapping; the record prices its mean), [U-C4] and the cells
#: per stored weight (a core type's written cells and array; a chip description derives max_axons or max_neurons from
#: it, drawn as themselves).
PRICING_ONLY: Tuple[str, ...] = (
    "activity_factor", "cores.cells_per_weight", "cores.compute_physics", "cores.operand.write_source",
    "cores.weight_cell_rows", "cores.write_granularity", "cores.write_physics",
    "cores.write_units_in_parallel", "cores_per_tile", "event_census_samples",
    "inference_batch_K", "onchip_arithmetic.lane_block", "onchip_arithmetic.lanes_per_core",
    "platform_physics_overrides", "platform_physics_profile", "tile_grid_cols",
    "tile_grid_rows", "write_overlap", "write_overlap.mode", "write_overlap.shadow_capacity_fraction",
    "write_ports",
)
PRESERVED_BY_CONSTRUCTION = "pricing-only, preserved by construction"


class CostDrawError(ToolchainRefusal, AssertionError):
    """The runner's partition of the cost-only set disagrees with the registry."""


def registry_paths() -> Iterator[Tuple[str, str]]:
    """``(path, decision class)`` of every registry key and of every classified nested field."""
    for key, entry in REGISTRY.items():
        yield key, str(entry.decision_class)
        if entry.value_schema is None:
            continue
        for path, schema in nested_schemas(entry.value_schema, key):
            if schema.decision_class is not None:
                yield path, str(schema.decision_class)


def cost_only_set() -> FrozenSet[str]:
    """The registry's cost_only set (keys and nested fields): the set the theorem box covers."""
    return frozenset(path for path, cls in registry_paths() if cls == COST_ONLY)


def partition() -> Dict[str, Tuple[str, ...]]:
    """The cost-only set split by what the code-level runner does with each path; refuses any drift."""
    parts = {"program_changing": PROGRAM_CHANGING, "derived_geometry": DERIVED_GEOMETRY,
             "drawn_by_fields": DRAWN_BY_FIELDS, "deferred_to_cl1": DEFERRED, "pricing_only": PRICING_ONLY}
    listed = [p for paths in parts.values() for p in paths]
    registry = cost_only_set()
    if len(listed) != len(set(listed)) or set(listed) != registry:
        raise CostDrawError(f"partition drift: unlisted {sorted(registry - set(listed))}, not cost_only "
                            f"{sorted(set(listed) - registry)}, duplicated "
                            f"{sorted(p for p in set(listed) if listed.count(p) > 1)}")
    return parts


@dataclass(frozen=True)
class DrawSpace:
    """The declared X3a declaration space (portfolio X3a, Variables); every range is inclusive."""

    core_types: Tuple[int, int] = (1, 3)
    axons: Tuple[int, int] = (4, 64)
    neurons: Tuple[int, int] = (4, 64)
    count: Tuple[int, int] = (1, 32)
    passes: Tuple[int, int] = (1, 8)
    granularities: Tuple[Mapping[str, str], ...] = ({}, {"threshold": "per_core"}, {"threshold": "per_neuron"})
    #: ``residency_plan``: the share of draws that declare one, and the ``index`` range of its ``index`` step.
    residency_rate: float = 0.5
    residency_index: Tuple[int, int] = (0, 1)
    #: CL-SG: the share of core types declaring per-axon weight sign (0 on the declared strata, whose seeds keep
    #: their declarations; the sign-split strata set it).
    sign_split_rate: float = 0.0


DEFAULT_DRAWS = DrawSpace()


def draw_declaration(seed: int, space: DrawSpace = DEFAULT_DRAWS, *,
                     pinned: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The program-changing cost-only fields, each drawn on its own; every value judged by its schema.

    ``pinned`` fields (an arm's targeting) replace the drawn ones before the optional keys are settled, so an
    optional key is set where the registry's relevance holds under the declaration that runs. The optional keys
    are drawn after every other field, so the other fields of a seed are those of the draw without them.
    Each core type's weight sign granularity is drawn last (one value per core type, consumed whatever the rate).
    ``cores.has_bias`` is function-bearing: it belongs to the instance, never to a draw
    (:func:`platform_constraints` adds it).
    """
    rng = random.Random(int(seed))
    cores: List[Dict[str, Any]] = []
    for _ in range(rng.randint(*space.core_types)):
        cores.append({"max_axons": rng.randint(*space.axons), "max_neurons": rng.randint(*space.neurons),
                      "count": rng.randint(*space.count)})
    declaration: Dict[str, Any] = {
        "cores": cores,
        "allow_coalescing": rng.random() < 0.5,
        "allow_neuron_splitting": rng.random() < 0.5,
        "allow_scheduling": rng.random() < 0.5,
        "max_schedule_passes": rng.randint(*space.passes),
        "core_value_granularity": dict(rng.choice(space.granularities)),
    }
    residency = _draw_residency(rng, space)
    for core in cores:
        if rng.random() < space.sign_split_rate:
            core[SIGN_GRANULARITY_FIELD] = PER_AXON
    declaration.update(pinned or {})
    if residency is not None:
        declaration["residency_plan"] = residency
    declaration = settled(declaration)
    for key, value in declaration.items():
        judge_declaration(REGISTRY[key], value, run_domain=None)
    return declaration


def _draw_residency(rng: random.Random, space: DrawSpace) -> Optional[Dict[str, Any]]:
    """``residency_plan`` field by field (``step``, then ``index`` where the step needs one), or None (absent).
    Every draw consumes the same three values, so presence never shifts another field's draw."""
    present = rng.random() < space.residency_rate
    step = rng.choice(RESIDENCY_STEP_RULES)
    index = rng.randint(*space.residency_index)
    if not present:
        return None
    return {"step": step, **({"index": index} if step == STEP_INDEX else {})}


def settled(declaration: Mapping[str, Any]) -> Dict[str, Any]:
    """``declaration`` without the optional keys the registry's relevance drops under it (``residency_plan``
    without ``allow_scheduling``): an irrelevant optional key is absent, never a refusal waiting to happen."""
    return {key: value for key, value in declaration.items()
            if key not in DRAWN_BY_FIELDS or REGISTRY[key].relevant.evaluate(declaration)}


def platform_constraints(declaration: Mapping[str, Any], *, hardware_bias: bool) -> Dict[str, Any]:
    """The platform constraints a deployment runs under: the draw plus the instance's bias mode per core."""
    out = dict(declaration)
    out["cores"] = [dict(core, has_bias=bool(hardware_bias)) for core in declaration["cores"]]
    return out


def drawn_paths(declaration: Mapping[str, Any]) -> FrozenSet[str]:
    """The registry paths a drawn declaration sets: whole keys for scalars, the drawn fields of ``cores``."""
    paths = set()
    for key, value in declaration.items():
        if key == "cores":
            paths.update(f"cores.{field}" for core in value for field in core)
        elif key in DRAWN_BY_FIELDS:
            paths.update(f"{key}.{field}" for field in value)
        else:
            paths.add(key)
    return frozenset(paths)


def legal(declaration: Mapping[str, Any]) -> List[str]:
    """Every registry violation of a declaration (empty for a legal one)."""
    errors: List[str] = []
    for key, value in declaration.items():
        schema = REGISTRY[key].value_schema
        if schema is not None:
            errors += value_errors(schema, value, key)
    return errors
