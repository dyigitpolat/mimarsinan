"""The programming census of a program on both planes: per-core payload records, the candidate's programming and
carry census, the executed residency marks a build seals (declared-only), and each plane's passes as the period
census reads them (``write_census.PassRow``)."""

from __future__ import annotations

from mimarsinan.deployment_record.build.pass_carry import (  # the candidate's carry census: re-exported
    boundary_widths_of as boundary_widths_of,
    candidate_carry_census as candidate_carry_census,
)
from mimarsinan.deployment_record.build.payload_sizes import (  # the candidate's one programming census and its type
    CandidateProgramming as CandidateProgramming,
    candidate_programming_census as candidate_programming_census,
    pass_program_bytes as pass_program_bytes,
)
from mimarsinan.deployment_record.build.program_census.record_plane import (
    _SingleStageProgram as _SingleStageProgram,
    core_record as core_record,
    pass_dependency_depth as pass_dependency_depth,
    segment_record as segment_record,
    residency_plan_record as residency_plan_record,
    RECORD_OPERANDS_UNSTATED as RECORD_OPERANDS_UNSTATED,
    record_program_passes as record_program_passes,
    declared_core_geometries as declared_core_geometries,
)
from mimarsinan.deployment_record.build.program_census.candidate_plane import (
    CANDIDATE_OPERANDS_UNSTATED as CANDIDATE_OPERANDS_UNSTATED,
    candidate_program_passes as candidate_program_passes,
)
from mimarsinan.deployment_record.build.program_census.build_plane import (
    mapping_program_passes as mapping_program_passes,
    _neural_passes as _neural_passes,
    _stage_union as _stage_union,
)
from mimarsinan.deployment_record.build.program_census.pass_rows import (
    _split_widths as _split_widths,
    pass_segments as pass_segments,
)
