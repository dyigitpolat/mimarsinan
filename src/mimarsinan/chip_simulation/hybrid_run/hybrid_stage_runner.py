"""Shared hybrid stage loop for nevresim, Lava, SANA-FE, and HCM backends."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from mimarsinan.mapping.platform.mapping_structure import BatchPipelineError
from mimarsinan.mapping.support.stage_order import (
    StageOrderError as StageOrderError,
    execution_neural_stages as execution_neural_stages,
    require_inputs_produced as require_inputs_produced,
)
from mimarsinan.mapping.support.wavefront_stages import program_slots, serves_slot


@dataclass
class HybridStageContext:
    """Per-stage context passed to hybrid stage callbacks."""

    stage_index: int
    stage: Any
    state_buffer: Dict[int, Any]
    remaining: Optional[Dict[int, int]] = None
    state_buffer_spikes: Optional[Dict[int, Any]] = None
    recorder: Any = None


def enumerate_execution_stages(stages):
    """Yield ``(index, program_stage, exec_stage)`` for every EXECUTED unit,
    with the same index arithmetic ``run_hybrid_stages`` uses (the fused
    bookkeeping context of a re-timed stage consumes one index). Reference-
    driven runners iterate THIS so their indices match recorded ones."""
    index = 0
    for stage in stages:
        levels = (
            getattr(stage, "retimed_level_stages", None)
            if stage.kind == "neural" else None
        )
        if levels:
            for level_stage in levels:
                yield index, stage, level_stage
                index += 1
            index += 1
        else:
            yield index, stage, stage
            index += 1


def _pop_intermediate_level_outputs(stage, levels, state_buffer) -> None:
    """Drop level outputs consumed only inside the fused stage (never read
    downstream: they are not in the fused stage's output map)."""
    fused_output_ids = {int(s.node_id) for s in stage.output_map}
    for level_stage in levels:
        for s in level_stage.output_map:
            if int(s.node_id) not in fused_output_ids:
                state_buffer.pop(int(s.node_id), None)


def run_hybrid_stages(
    mapping,
    state_buffer: Dict[int, Any],
    *,
    on_neural,
    on_compute,
    after_neural=None,
    after_compute=None,
    finalize=None,
    on_unknown=None,
    context_factory: Optional[Callable[[int, Any, Dict[int, Any]], HybridStageContext]] = None,
    stage_timer=None,
    timed_samples: Optional[int] = None,
    input_slot: Optional[int] = None,
    on_other_slot=None,
) -> Any:
    """Iterate ``mapping.stages`` with optional post-stage hooks.

    Callbacks may accept either ``HybridStageContext`` or the legacy
    ``(stage_index, stage, state_buffer)`` triple for backward compatibility.
    Stage indices enumerate EXECUTION units (level stages included), so both
    certification twins see identical per-unit ordinals.

    ``stage_timer`` (opt-in, default ``None`` — byte-identical behavior): a
    ``stage_timing.StageTimer`` that wraps every ``on_compute`` invocation to
    accumulate the measured host-op wall. Neural segments are untimed — the
    chip simulator measures those. [U-HOST] ``timed_samples``: the samples this
    traversal carries, stated by the runner that drives it (each timed call's
    count); a timed call without it refuses by name (``stage_timing``).

    [thru:w2] A program of input slots (the batch pipeline) is run one input slot at a time, on that slot's rows only
    (``input_slot``; ``hybrid_execution.input_slot_runs``): another slot's stage is not run, its index consumed as if
    run, and handed to ``on_other_slot`` (an executor keeping the weights it loads, which every slot's resident stages
    run on). A run of such a program that names no slot is refused by name.
    """
    if input_slot is None and program_slots(mapping.stages) is not None:
        raise BatchPipelineError(
            "batch_pipeline_slots: a program of input slots runs one input slot's rows at a time, and this stage loop "
            "was given no input slot; its executor runs each slot's rows (hybrid_execution.input_slot_runs) or refuses")

    def _ctx(index: int, stage) -> HybridStageContext:
        if context_factory is not None:
            return context_factory(index, stage, state_buffer)
        return HybridStageContext(
            stage_index=index, stage=stage, state_buffer=state_buffer,
        )

    index = 0
    for stage in mapping.stages:
        if input_slot is not None and not serves_slot(stage, input_slot):
            ctx = _ctx(index, stage)
            levels = getattr(stage, "retimed_level_stages", None) if stage.kind == "neural" else None
            index += len(levels) + 1 if levels else 1
            if on_other_slot is not None:
                _invoke_cb(on_other_slot, ctx)
            continue
        if stage.kind == "neural":
            levels = getattr(stage, "retimed_level_stages", None)
            if levels:
                # The level stages ARE the neural execution; the fused stage
                # keeps program-level bookkeeping (input decref) and its
                # outputs are stored by the levels under the same node ids.
                for level_stage in levels:
                    require_inputs_produced(level_stage, state_buffer, input_slot)
                    _invoke_cb(on_neural, _ctx(index, level_stage))
                    index += 1
                if after_neural is not None:
                    _invoke_cb(after_neural, _ctx(index, stage))
                index += 1
                _pop_intermediate_level_outputs(stage, levels, state_buffer)
                continue
            ctx = _ctx(index, stage)
            index += 1
            require_inputs_produced(stage, state_buffer, input_slot)
            _invoke_cb(on_neural, ctx)
            if after_neural is not None:
                _invoke_cb(after_neural, ctx)
        elif stage.kind == "compute":
            ctx = _ctx(index, stage)
            index += 1
            require_inputs_produced(stage, state_buffer, input_slot)
            if stage_timer is not None:
                with stage_timer.time_compute_stage(ctx.stage_index, stage.name, timed_samples):
                    _invoke_cb(on_compute, ctx)
            else:
                _invoke_cb(on_compute, ctx)
            if after_compute is not None:
                _invoke_cb(after_compute, ctx)
        else:
            ctx = _ctx(index, stage)
            index += 1
            if on_unknown is not None:
                _invoke_cb(on_unknown, ctx)
            else:
                raise ValueError(f"Unknown hybrid stage kind: {stage.kind!r}")
    if finalize is not None:
        return finalize(state_buffer)
    return state_buffer


def _invoke_cb(cb: Callable, ctx: HybridStageContext) -> None:
    sig = inspect.signature(cb)
    params = list(sig.parameters.values())
    if not params:
        cb()
        return
    first = params[0].name
    if first in ("ctx", "context"):
        cb(ctx)
    else:
        cb(ctx.stage_index, ctx.stage, ctx.state_buffer)
