"""The program an evidence run executes: the deployment's own containers copied one level deep, so what an executor
memoizes on a program, a stage, a core mapping, a core or a host op (latencies, spans, refcounts) stays off the
deployed artifact, while every weight, wire and placement is the deployment's object. A host module is copied whole: a
spiking encoder keeps its last membrane on itself."""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple


def _shell(obj: Any) -> Any:
    out = object.__new__(type(obj))
    out.__dict__.update(obj.__dict__)
    return out


def executed_copy(program: Any) -> Tuple[Any, Dict[int, Any]]:
    """``(copy, {id of a copied stage or level stage: the program's own})``; a core mapping or a host op two stages
    share stays shared."""
    held: Dict[int, Any] = {}
    origin: Dict[int, Any] = {}
    modules: Dict[int, Any] = {}

    def once(obj: Any, copied: Any) -> Any:
        if obj is None:
            return None
        if id(obj) not in held:
            held[id(obj)] = copied(obj)
        return held[id(obj)]

    def host_op(op: Any) -> Any:
        out = _shell(op)
        out.params = dict(op.params or {})
        if out.params.get("module") is not None:
            out.params["module"] = copy.deepcopy(out.params["module"], modules)
        return out

    def mapping(hcm: Any) -> Any:
        out = _shell(hcm)
        out.cores = [_shell(core) for core in hcm.cores]
        return out

    def stage(source: Any) -> Any:
        out = _shell(source)
        origin[id(out)] = source
        out.hard_core_mapping = once(source.hard_core_mapping, mapping)
        out.compute_op = once(source.compute_op, host_op)
        levels = getattr(source, "retimed_level_stages", None)
        if levels:
            out.retimed_level_stages = [stage(level) for level in levels]
        return out

    out = _shell(program)
    out.stages = [stage(s) for s in program.stages]
    return out, origin
