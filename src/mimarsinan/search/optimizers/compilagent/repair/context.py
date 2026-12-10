"""What the agent reads about a target before its first candidate: where the unmodified model stops, and the source
code at the stop (the model's own class, the classes of the frames where tracing stopped, the classes of the modules
whose operations the conversion refuses). Built by trusted code from the target's baseline verdict."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import timm  # pyright: ignore[reportMissingImports]  # optional: the repair layer's model source, not a declared dependency
import torch.nn as nn
import torchvision

MAX_CLASS_LINES = 160
MAX_EXCERPT_CHARS = 14000


def stop_summary(verdict: Dict[str, Any]) -> str:
    """The first gate the unmodified model fails, in its own words, with the stop's sites."""
    for gate in verdict.get("gates", []):
        if not gate.get("ok"):
            lines = [f"{gate.get('gate')}: {gate.get('words')}"]
            if gate.get("sites"):
                lines.append("stop site (innermost last): " + " -> ".join(gate["sites"]))
            for op in (gate.get("unsupported_ops") or [])[:8]:
                lines.append(f"unsupported operation: {op.get('op_type')} at FX node {op.get('node')}: "
                             f"{op.get('reason')}")
            return "\n".join(lines)
    return "the unmodified model passes every gate"


def _class_source(cls: type) -> Optional[str]:
    try:
        lines = inspect.getsource(cls).splitlines()
    except (OSError, TypeError):
        return None
    if len(lines) > MAX_CLASS_LINES:
        lines = lines[:MAX_CLASS_LINES] + [f"    # ... ({len(lines) - MAX_CLASS_LINES} more lines)"]
    return "\n".join(lines)


def _enclosing_definition(path: str, line: int) -> Optional[Tuple[str, str]]:
    """The class (else the function) of ``path`` that encloses ``line``: (title, source)."""
    try:
        text = Path(path).read_text()
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return None
    enclosing = [node for node in ast.walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.lineno <= line <= (node.end_lineno or 0)]
    classes = [node for node in enclosing if isinstance(node, ast.ClassDef)]
    pool = classes or enclosing
    if not pool:
        return None
    best = max(pool, key=lambda node: node.lineno)  # the innermost
    lines = text.splitlines()[best.lineno - 1:best.end_lineno]
    if len(lines) > MAX_CLASS_LINES:
        lines = lines[:MAX_CLASS_LINES] + [f"    # ... ({len(lines) - MAX_CLASS_LINES} more lines)"]
    kind = "class" if isinstance(best, ast.ClassDef) else "function"
    return f"{kind} {best.name} ({Path(path).name}:{best.lineno})", "\n".join(lines)


def _site_paths(sites: List[str]) -> List[Tuple[str, int]]:
    out = []
    for site in sites:
        match = re.match(r"(.+?):(\d+) in ", site)
        if match:
            out.append((match.group(1), int(match.group(2))))
    return out


def _resolve(short: str) -> Optional[str]:
    """A site's path as the worker shortens it (relative to site-packages) back to a file."""
    if Path(short).is_file():
        return short
    for root in {str(Path(m.__file__).resolve().parent.parent) for m in _libraries() if m.__file__}:  # the site-packages folder
        candidate = Path(root) / short
        if candidate.is_file():
            return str(candidate)
    return None


def _libraries():
    return (timm, torchvision)


def _modules_of_nodes(model: nn.Module, nodes: List[str]) -> List[nn.Module]:
    names = {name.replace(".", "_"): module for name, module in model.named_modules() if name}
    found = []
    for node in nodes:
        best = max((n for n in names if node.startswith(n)), key=len, default=None)
        if best is not None:
            found.append(names[best])
    return found


def source_excerpts(model: nn.Module, verdict: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The definitions at the stop's sites (innermost first), the classes of refused operations' modules, then the
    model's own class, within a size budget."""
    excerpts: List[Tuple[str, str]] = []
    seen: set = set()

    def add(title: str, text: Optional[str]) -> None:
        if text and title not in seen:
            seen.add(title)
            excerpts.append((title, text))

    for gate in verdict.get("gates", []):
        if gate.get("ok"):
            continue
        for short, line in reversed(_site_paths(gate.get("sites") or [])):
            path = _resolve(short)
            found = _enclosing_definition(path, line) if path else None
            if found:
                add(*found)
        nodes = [str(op.get("node")) for op in gate.get("unsupported_ops") or []]
        for module in _modules_of_nodes(model, nodes):
            add(f"class {type(module).__name__} (owns a refused operation)", _class_source(type(module)))
        break
    add(f"class {type(model).__name__} (the model)", _class_source(type(model)))  # last: the stop's code comes first
    total, kept = 0, []
    for title, text in excerpts:
        if total + len(text) > MAX_EXCERPT_CHARS and kept:
            break
        kept.append((title, text))
        total += len(text)
    return kept


def module_tree(model: nn.Module, depth: int = 2, limit: int = 60) -> str:
    """The model's submodules to ``depth``, with their classes (names the rewrite can address)."""
    rows = []
    for name, module in model.named_modules():
        if name and name.count(".") < depth:
            rows.append(f"{name}: {type(module).__name__}")
        if len(rows) >= limit:
            rows.append("...")
            break
    return "\n".join(rows)


def _simple(value) -> bool:
    return isinstance(value, (bool, int, float, str, tuple)) and len(repr(value)) <= 60


def instance_attributes(model: nn.Module, verdict: Dict[str, Any], limit: int = 4) -> str:
    """For each class at the stop's sites: the first instance in the model, its module path, its plain attributes
    and its submodules (what a rewrite may read from it)."""
    classes: List[str] = []
    for gate in verdict.get("gates", []):
        if gate.get("ok"):
            continue
        for site in gate.get("sites") or []:
            match = re.search(r" in (\w+)\.forward", site) or re.search(r" in (\w+):", site)
            if match and match.group(1) not in classes:
                classes.append(match.group(1))
        break
    blocks = []
    for cls_name in classes:
        for path, module in model.named_modules():
            if type(module).__name__ != cls_name:
                continue
            plain = {k: v for k, v in vars(module).items() if not k.startswith("_") and _simple(v)}
            children = [f"{name}: {type(child).__name__}" for name, child in module.named_children()]
            count = sum(1 for _, m in model.named_modules() if type(m).__name__ == cls_name)
            blocks.append(f"{path or '(the model)'} is a {cls_name} ({count} instances in the model). Attributes: "
                          + ", ".join(f"{k}={v!r}" for k, v in list(plain.items())[:24])
                          + (". Submodules: " + ", ".join(children[:16]) if children else ""))
            break
        if len(blocks) >= limit:
            break
    return "\n".join(blocks)


__all__ = ["instance_attributes", "module_tree", "source_excerpts", "stop_summary"]
