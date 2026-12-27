"""A check's failures in words: the exception, the toolchain's refusal by name and its root, the unsupported
operations it names, and the innermost frames of model or candidate code with their source lines."""

from __future__ import annotations

import traceback
from typing import Any, Dict, List

from mimarsinan.common.refusal import refusal_in_chain


def first_line(exc: BaseException, limit: int = 400) -> str:
    text = str(exc).strip().splitlines()
    return (f"{type(exc).__name__}: {text[0] if text else ''}")[:limit]


def _is_library_frame(name: str) -> bool:
    if "/torch/" in name and "/torchvision/" not in name:
        return True
    if "/mimarsinan/" in name:
        return True
    return "/python3." in name and "site-packages" not in name


def model_frames(exc: BaseException, limit: int = 3) -> List[str]:
    """The innermost frames of model or candidate code (not torch, not the toolchain), with their source lines."""
    frames: List[str] = []
    seen, current = set(), exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for frame in traceback.extract_tb(current.__traceback__) if current.__traceback__ else []:
            if _is_library_frame(frame.filename):
                continue
            short = frame.filename.split("site-packages/")[-1]
            frames.append(f"{short}:{frame.lineno} in {frame.name}: {(frame.line or '').strip()}"[:300])
        current = current.__cause__ or current.__context__
    return frames[-limit:]


def _root_refusal(refusal: BaseException) -> BaseException:
    root, seen = refusal, set()
    while id(root) not in seen:
        seen.add(id(root))
        inner = getattr(getattr(root, "result", None), "error", None)
        inner_refusal = refusal_in_chain(inner) if isinstance(inner, BaseException) else None
        if inner_refusal is None:
            return root
        root = inner_refusal
    return root


def refusal_words(exc: BaseException) -> Dict[str, Any]:
    """A toolchain refusal by its name, its root refusal, the unsupported operations it names, and the site."""
    refusal = refusal_in_chain(exc)
    root = None if refusal is None else _root_refusal(refusal)
    out: Dict[str, Any] = {
        "exception": first_line(exc),
        "refusal": None if refusal is None else type(refusal).__name__,
        "root_refusal": None if root is None else type(root).__name__,
        "root_reason": None if root is None else first_line(root, 1200),
        "sites": model_frames(exc),
        "first_diverging_node": getattr(refusal, "first_diverging_node", None),
    }
    result = getattr(refusal, "result", None)
    for key in ("relative_error", "bound", "compared_on", "reason", "stage"):
        value = getattr(result, key, None) if result is not None else None
        if value is not None:
            out[key] = value if isinstance(value, (int, float, str)) else str(value)
    for node in (root, refusal):
        report = getattr(node, "report", None)
        if report is not None and hasattr(report, "unsupported_ops"):
            out["unsupported_ops"] = [
                {"node": str(getattr(op, "node_name", "")), "op_type": str(getattr(op, "op_type", "")),
                 "reason": str(getattr(op, "reason", ""))[:240]} for op in report.unsupported_ops][:12]
            out["unsupported_count"] = len(report.unsupported_ops)
            break
    return out


__all__ = ["first_line", "model_frames", "refusal_words"]
