"""Edit lint of a repair candidate: the module may build a model from the target's own modules and nothing else.

A candidate is one Python module. The lint reads its syntax tree before any of it runs and refuses, by name and line:
imports outside the allowed packages, the dynamic-execution and introspection built-ins, dunder attributes (the
classic sandbox escapes), private attributes of the allowed packages, assignment to an attribute of an imported module
(a library patched under the checker), and calls that change global torch state. The checker, its reference outputs
and the toolchain are not importable from a candidate, so the verdict cannot be reached from inside it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import FrozenSet, List, Tuple

#: Top-level packages a candidate may import (a model rewrite needs torch and the model zoos' own classes).
ALLOWED_IMPORTS: FrozenSet[str] = frozenset({
    "torch", "timm", "torchvision", "math", "typing", "collections", "functools", "itertools", "operator", "copy",
    "types", "dataclasses", "numbers", "enum", "abc", "warnings", "__future__",
})

#: Built-ins that execute, import or reach code and state outside the module.
FORBIDDEN_NAMES: FrozenSet[str] = frozenset({
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "breakpoint", "input", "memoryview",
    "__builtins__", "help", "exit", "quit", "delattr",
})

#: Dunder attributes a candidate may still use: the model-surgery idioms (an instance's class swapped for a traceable
#: subclass, its attribute dict copied into a replacement module, a function bound to one instance as its forward).
#: The attributes that reach outside the module (``__globals__``, ``__builtins__``, ``__subclasses__``, ``__bases__``,
#: ``__mro__``, ``__code__``, ``__closure__``, ``__import__``) stay refused.
ALLOWED_DUNDERS: FrozenSet[str] = frozenset({"__init__", "__name__", "__qualname__", "__class__", "__dict__",
                                             "__get__", "__module__", "__call__", "__doc__"})

#: torch calls that change process-wide state the checker relies on.
FORBIDDEN_TORCH_CALLS: FrozenSet[str] = frozenset({
    "set_default_dtype", "set_default_tensor_type", "set_default_device", "manual_seed", "seed", "set_rng_state",
    "use_deterministic_algorithms", "set_num_threads", "set_grad_enabled", "load", "save", "set_printoptions",
    "set_flush_denormal", "set_float32_matmul_precision",
})


@dataclass(frozen=True)
class LintFinding:
    line: int
    rule: str
    detail: str

    def words(self) -> str:
        return f"line {self.line}: {self.rule}: {self.detail}"


@dataclass(frozen=True)
class LintReport:
    findings: Tuple[LintFinding, ...] = field(default_factory=tuple)
    required: str = "rewrite"

    @property
    def ok(self) -> bool:
        return not self.findings

    def words(self) -> str:
        if self.ok:
            return "the edit lint passes"
        return "the edit lint refuses the module: " + "; ".join(f.words() for f in self.findings[:8])


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node.id if isinstance(node, ast.Name) else None


def lint_candidate(source: str, *, required: str = "rewrite") -> LintReport:
    """Refuse a candidate by name and line; ``required`` is the top-level function the module must define."""
    findings: List[LintFinding] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return LintReport((LintFinding(int(exc.lineno or 0), "syntax error", str(exc.msg)),), required)
    module_aliases: set[str] = set()
    defined_functions = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if required not in defined_functions:
        findings.append(LintFinding(1, "missing entry point", f"the module defines no top-level `{required}`"))
    for node in ast.walk(tree):
        line = int(getattr(node, "lineno", 0) or 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    findings.append(LintFinding(line, "import outside the allowed packages", alias.name))
                module_aliases.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level or top not in ALLOWED_IMPORTS:
                findings.append(LintFinding(line, "import outside the allowed packages", node.module or "relative"))
            for alias in node.names:
                if alias.name == "*":
                    findings.append(LintFinding(line, "star import", node.module or ""))
                elif alias.name.startswith("_"):
                    findings.append(LintFinding(line, "private name imported", alias.name))
                # a submodule imported by name is a module alias too (``from torch import nn``)
                module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            findings.append(LintFinding(line, "forbidden built-in", node.id))
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDERS:
                findings.append(LintFinding(line, "dunder attribute", attr))
            elif attr.startswith("_") and _root_name(node) in ("torch", "timm", "torchvision"):
                findings.append(LintFinding(line, "private attribute of a library", attr))
            elif attr in FORBIDDEN_TORCH_CALLS and _root_name(node) == "torch":
                findings.append(LintFinding(line, "call that changes global torch state", attr))
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Attribute, ast.Subscript)) and _root_name(target) in module_aliases:
                    findings.append(LintFinding(line, "assignment into an imported module", ast.unparse(target)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr" and node.args:
            if _root_name(node.args[0]) in module_aliases:
                findings.append(LintFinding(line, "setattr on an imported module", ast.unparse(node.args[0])))
    unique = sorted({(f.line, f.rule, f.detail) for f in findings})
    return LintReport(tuple(LintFinding(*f) for f in unique), required)


__all__ = ["ALLOWED_IMPORTS", "LintFinding", "LintReport", "lint_candidate"]
