"""The site of a refused FX node in words: the module that owns it (``nn_module_stack``), its class, and the line of
the class's source that calls the refused operation. The conversion names a refusal by its FX node; the agent needs
the code that produced it."""

from __future__ import annotations

import importlib
import inspect
import re
from typing import Any, Dict, List, Optional, Tuple

import torch.fx as fx

NODE = re.compile(r"FX node '([^']+)'")


def _class_of(entry: Any) -> Optional[type]:
    if isinstance(entry, type):
        return entry
    if isinstance(entry, str) and "." in entry:
        module, _, name = entry.rpartition(".")
        found = getattr(importlib.import_module(module), name, None) if module else None
        return found if isinstance(found, type) else None
    return None


def node_owners(traced: fx.GraphModule) -> Dict[str, Tuple[str, Optional[type]]]:
    """FX node name -> (the innermost module's path, its class), from the tracer's module stack."""
    owners: Dict[str, Tuple[str, Optional[type]]] = {}
    for node in traced.graph.nodes:
        stack = node.meta.get("nn_module_stack") or {}
        if stack:
            path, cls = list(stack.values())[-1]
            owners[node.name] = (str(path), _class_of(cls))
    return owners


def _operation(node_name: str) -> str:
    return re.sub(r"_\d+$", "", node_name)


def _line_of(cls: type, operation: str) -> Tuple[str, int, str]:
    """The first line of ``cls``'s source that calls ``operation`` (else its forward's first line)."""
    lines, start = inspect.getsourcelines(cls)
    filename = inspect.getsourcefile(cls) or "?"
    short = filename.split("site-packages/")[-1]
    token = re.compile(rf"\b{re.escape(operation)}\s*\(")
    for offset, text in enumerate(lines):
        if token.search(text):
            return short, start + offset, text.strip()
    for offset, text in enumerate(lines):
        if "def forward" in text:
            return short, start + offset, text.strip()
    return short, start, lines[0].strip()


def refused_node_sites(words: Dict[str, Any], owners: Dict[str, Tuple[str, Optional[type]]],
                       limit: int = 4) -> List[str]:
    """Sites in the worker's format (``file:line in Class.forward: code``, module path appended) for every FX node a
    refusal names (its unsupported operations and the nodes its text names)."""
    names = [str(op.get("node")) for op in words.get("unsupported_ops") or []]
    names += NODE.findall(" ".join(str(words.get(k) or "") for k in ("root_reason", "exception", "reason")))
    found: Dict[Tuple[str, int], List[str]] = {}
    described: Dict[Tuple[str, int], str] = {}
    for name in dict.fromkeys(names):
        owner = owners.get(name)
        if owner is None:
            continue
        path, cls = owner
        if cls is None:
            continue
        try:
            short, line, code = _line_of(cls, _operation(name))
        except (OSError, TypeError):
            continue
        found.setdefault((short, line), []).append(path)
        described.setdefault((short, line), f"{short}:{line} in {cls.__name__}.forward: {code}")
    sites = []
    for key, paths in list(found.items())[:limit]:
        more = f" and {len(paths) - 1} more" if len(paths) > 1 else ""
        sites.append(f"{described[key]} [module {paths[0]}{more}]"[:320])
    return sites


__all__ = ["node_owners", "refused_node_sites"]
