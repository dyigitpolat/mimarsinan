"""The candidate process: one repair candidate against the toolchain's own checks, answered in words.

The trusted part runs first (``reference.trusted_reference``: the target, its randomized fp64 reference, the probe's
inputs and the reference outputs, fingerprinted). Only then is the candidate module linted and imported, and its
``rewrite(model)`` receives pristine copies of the reference at both weight draws. The gates follow, each with a
verdict in words, the first failure ending the check: the rewrite runs, the library functions are untouched, the
trace (stop name and site), equality with the ORIGINAL model at both weight draws, the toolchain's conversion test
unchanged (``probe_witness_conversion``), the converted program's outputs against the ORIGINAL model's, the host MAC
share under its cap and, with a chip, the chip's mapping verdict. The parent compares the fingerprints with the
target's trusted ones.

usage: python -m mimarsinan.certification.repair.worker --target T.json --out V.json
       [--candidate C.py] [--host-share-cap 0.55] [--chip CHIP.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from mimarsinan.certification.repair.chip_gate import chip_verdict, require_chip_gate
from mimarsinan.certification.repair.lint import lint_candidate
from mimarsinan.certification.repair.sites import node_owners, refused_node_sites
from mimarsinan.certification.repair.reference import (
    INPUT_SETS,
    changed_callables,
    library_fingerprint,
    select_output,
    state_digest,
    trusted_reference,
)
from mimarsinan.certification.repair.targets import RepairTarget
from mimarsinan.certification.repair.words import first_line, model_frames, refusal_words
from mimarsinan.mapping.map_model_to_ir import map_model_to_ir
from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING, DeployedConversion
from mimarsinan.mapping.verification.onchip_fraction import estimate_onchip_fraction
from mimarsinan.mapping.verification.onchip_majority import count_host_ops
from mimarsinan.torch_mapping.conversion_probe import guarded
from mimarsinan.torch_mapping.converter import probe_witness_conversion, trace_and_convert
from mimarsinan.torch_mapping.torch_graph_tracer import trace_model
from mimarsinan.torch_mapping.value_parity.comparison import relative_error
from mimarsinan.torch_mapping.value_parity.rounding import (
    EXACTNESS_ACCEPTANCE,
    conversion_value_bound,
    weight_layer_depth,
)
from mimarsinan.torch_mapping.value_parity.witness import faithful_copy


class Verdict:
    def __init__(self) -> None:
        self.gates: List[Dict[str, Any]] = []
        self.started = time.time()

    def add(self, gate: str, ok: bool, words: str, **data: Any) -> bool:
        self.gates.append({"gate": gate, "ok": bool(ok), "words": words, "t_s": round(time.time() - self.started, 2),
                           **data})
        return bool(ok)


def compare(got_raw: Any, want: torch.Tensor, bound: float) -> Tuple[bool, Dict[str, Any]]:
    got, exc = guarded(lambda: select_output(got_raw))
    if exc is not None:
        return False, {"why": str(exc)}
    assert got is not None, "guarded returns a result or an exception"
    if tuple(got.shape) != tuple(want.shape):
        return False, {"why": f"output shape {tuple(got.shape)} differs from the original's {tuple(want.shape)}"}
    delta = relative_error(got.detach().double(), want)
    return delta.relative_error <= bound, {"relative_error": float(delta.relative_error),
                                           "max_abs_error": float(delta.max_abs_error), "bound": bound}


def equality_gate(verdict: Verdict, gate: str, run: Callable[[torch.Tensor], Any], ref: Dict[str, Any],
                  bound: float, sets: Tuple[str, ...] = INPUT_SETS, want_second: bool = False) -> bool:
    worst: Dict[str, Any] = {"relative_error": 0.0}
    for key in sets:
        with torch.no_grad():
            got, exc = guarded(lambda: run(ref["inputs"][key]))
        if exc is not None:
            return verdict.add(gate, False, f"{gate}: the model raised on the {key} inputs: {first_line(exc)}",
                               sites=model_frames(exc), compared_on=key)
        ok, data = compare(got, ref["want_second"] if want_second else ref["want"][key], bound)
        if "why" in data:
            return verdict.add(gate, False, f"{gate}: on the {key} inputs: {data['why']}", compared_on=key)
        if data["relative_error"] >= worst["relative_error"]:
            worst = {**data, "compared_on": key}
        if not ok:
            return verdict.add(gate, False, f"{gate}: FAILED on the {key} inputs: relative error "
                               f"{data['relative_error']:.3e} above the bound {bound:.3e} (max abs difference "
                               f"{data['max_abs_error']:.3e})", **worst)
    return verdict.add(gate, True, f"{gate}: equal within the bound {bound:.3e} (worst relative error "
                       f"{worst['relative_error']:.3e} on the {worst.get('compared_on')} inputs)", **worst)


def mac_census(model: nn.Module, target: RepairTarget) -> Dict[str, Any]:
    """Host MACs by the toolchain's two counters (``estimate_onchip_fraction`` and ``count_host_ops`` on the IR)."""
    shape = tuple(target.input_shape)
    flow = trace_and_convert(model, shape, "cpu", packaging=MVM_PACKAGING,
                             decompose_leaf_modules=target.decompose_leaf_modules).flow
    mapper_repr = flow.get_mapper_repr()
    try:
        ir = map_model_to_ir(mapper_repr)
    finally:
        mapper_repr.clear_ir_caches()
    estimate = estimate_onchip_fraction(
        flow, shape, int(target.num_classes or 1000), metric="macs",
        conversion=DeployedConversion(packaging=MVM_PACKAGING, decompose_leaf_modules=target.decompose_leaf_modules))
    ir_host = int(count_host_ops(ir))
    agree = ir_host == int(estimate.host)
    host = ir_host if agree else max(ir_host, int(estimate.host))
    total = int(estimate.total)
    return {"count_host_ops": ir_host, "estimate_host_macs": int(estimate.host), "total_macs": total,
            "counters_agree": agree, "host_mac_share": (host / total) if total else None}


def load_rewrite(verdict: Verdict, candidate: Optional[Path]) -> Optional[Callable[[nn.Module], nn.Module]]:
    """The candidate's ``rewrite`` after the lint (``None``: refused); no candidate is the unmodified model."""
    if candidate is None:
        verdict.add("lint", True, "no candidate: the unmodified model")
        return lambda model: model
    report = lint_candidate(Path(candidate).read_text())
    if not verdict.add("lint", report.ok, report.words()):
        return None
    spec = importlib.util.spec_from_file_location(f"repair_candidate_{os.getpid()}", candidate)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    _, exc = guarded(lambda: spec.loader.exec_module(module))  # type: ignore[union-attr]
    if exc is not None:
        verdict.add("rewrite runs", False, f"the module failed at import: {first_line(exc)}", sites=model_frames(exc))
        return None
    return getattr(module, "rewrite")


def apply_rewrite(verdict: Verdict, rewrite: Callable[[nn.Module], nn.Module], ref: Dict[str, Any]):
    def run(pristine: nn.Module) -> nn.Module:
        rewritten = rewrite(faithful_copy(pristine))
        if not isinstance(rewritten, nn.Module):
            raise TypeError(f"rewrite returned {type(rewritten).__name__}, not an nn.Module")
        return rewritten.to(torch.float64).eval()

    pair, exc = guarded(lambda: (run(ref["pristine"]), run(ref["second_pristine"])))
    if exc is not None:
        verdict.add("rewrite runs", False, f"rewrite(model) raised: {first_line(exc)}", sites=model_frames(exc))
        return None
    verdict.add("rewrite runs", True, "rewrite(model) returned a module")
    return pair


def trace_gate(verdict: Verdict, rewritten: nn.Module, shape: Tuple[int, ...]) -> Tuple[Optional[int], Dict]:
    """The weight-layer depth (``None``: the tracer stops) and every traced node's owning module."""
    traced, exc = guarded(lambda: trace_model(faithful_copy(rewritten), shape, device="cpu"))
    if exc is not None:
        words = refusal_words(exc)
        verdict.add("traces", False, "the toolchain's tracer stops: " + (words.get("root_reason") or
                                                                           words["exception"]), **words)
        return None, {}
    assert traced is not None, "guarded returns a result or an exception"
    depth = int(weight_layer_depth(traced))
    verdict.add("traces", True, f"the toolchain's tracer follows the model ({len(traced.graph.nodes)} nodes, "
                f"weight-layer depth {depth})", weight_layer_depth=depth)
    return depth, node_owners(traced)


def conversion_gate(verdict: Verdict, rewritten: nn.Module, target: RepairTarget, owners: Optional[Dict] = None) -> bool:
    shape = tuple(target.input_shape)
    results, exc = guarded(lambda: probe_witness_conversion(faithful_copy(rewritten), shape, packaging=MVM_PACKAGING,
                                                            decompose_leaf_modules=target.decompose_leaf_modules))
    if exc is not None:
        words = refusal_words(exc)
        words["sites"] = refused_node_sites(words, owners or {}) + list(words.get("sites") or [])
        head = words.get("refusal") or "an error that names no refusal"
        detail = words.get("root_reason") or words["exception"]
        ops = "; ".join(f"{o['op_type']} at {o['node']}: {o['reason']}" for o in words.get("unsupported_ops", [])[:6])
        return verdict.add("conversion test", False, f"the conversion refuses ({head}): {detail}"
                           + (f" | unsupported operations: {ops}" if ops else ""), **words)
    assert results is not None, "guarded returns a result or an exception"
    stages = [{"stage": r.stage, "ok": bool(r.ok), "relative_error": r.relative_error, "bound": r.bound,
               "compared_on": r.compared_on} for r in results]
    ok = all(s["ok"] for s in stages)
    return verdict.add("conversion test", ok, f"the toolchain's conversion test {'passes' if ok else 'fails'}: "
                       + ", ".join(f"{s['stage']} {s['relative_error']:.3e} <= {s['bound']:.3e}" for s in stages
                                   if s["relative_error"] is not None), stages=stages,
                       worst_relative_error=max(float(s["relative_error"] or 0.0) for s in stages))


def run_gates(target: RepairTarget, candidate: Optional[Path], *, host_share_cap: float,
              chip: Optional[Dict[str, Any]] = None, ref: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Every gate on one candidate; ``ref``: a trusted reference built before (one per target for many candidates)."""
    if chip is not None:
        require_chip_gate()
    verdict = Verdict()
    shape = tuple(target.input_shape)
    ref = trusted_reference(target) if ref is None else ref
    out: Dict[str, Any] = {"target": target.id, "reference_state_digest": ref["state_digest"],
                           "reference_outputs_digest": ref["outputs_digest"], "candidate": str(candidate or "")}
    before = library_fingerprint()

    def done(stage: str, complete: bool = False) -> Dict[str, Any]:
        out.update({"stage_reached": stage, "complete": complete, "gates": verdict.gates,
                    "wall_s": round(time.time() - verdict.started, 2),
                    "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3)})
        out["ok"] = complete and all(g["ok"] for g in verdict.gates)
        return out

    rewrite = load_rewrite(verdict, candidate)
    if rewrite is None:
        return done("lint" if not verdict.gates[-1]["ok"] and verdict.gates[-1]["gate"] == "lint" else "import")
    pair = apply_rewrite(verdict, rewrite, ref)
    if pair is None:
        return done("rewrite")
    rewritten, rewritten_second = pair
    changed = changed_callables(before, library_fingerprint())
    if not verdict.add("integrity", not changed and state_digest(ref["pristine"]) == ref["state_digest"],
                       "the library functions and the reference are untouched" if not changed else
                       f"the candidate changed library callables: {changed[:6]}"):
        return done("integrity")
    depth, owners = trace_gate(verdict, rewritten, shape)
    bound = conversion_value_bound(depth) if depth is not None else EXACTNESS_ACCEPTANCE
    out["bound"] = bound
    equal = equality_gate(verdict, "equal to the original", rewritten, ref, bound)
    equal_second = equality_gate(verdict, "equal to the original at a second weight draw", rewritten_second, ref,
                                 bound, sets=("seeded",), want_second=True)
    if depth is None:
        return done("trace")
    if not (equal and equal_second):
        return done("equality")
    if not conversion_gate(verdict, rewritten, target, owners):
        return done("conversion test")
    flow, exc = guarded(lambda: trace_and_convert(faithful_copy(rewritten), shape, "cpu", packaging=MVM_PACKAGING,
                                                  decompose_leaf_modules=target.decompose_leaf_modules).flow.eval())
    if exc is not None:
        verdict.add("converted equals the original", False, f"the conversion failed: {first_line(exc)}",
                    **refusal_words(exc))
        return done("converted equality")
    assert flow is not None, "guarded returns a result or an exception"
    if not equality_gate(verdict, "converted equals the original", flow, ref, bound):
        return done("converted equality")
    del flow
    census, exc = guarded(lambda: mac_census(faithful_copy(rewritten).to(torch.float32), target))
    if exc is not None:
        verdict.add("host share", False, f"the MAC census failed: {first_line(exc)}", **refusal_words(exc))
        return done("host share")
    assert census is not None, "guarded returns a result or an exception"
    share = census["host_mac_share"]
    ok = share is not None and share <= host_share_cap
    if not verdict.add("host share", ok, f"host MAC share {share if share is None else round(share, 4)} "
                       f"{'within' if ok else 'above'} the cap {host_share_cap}", **census):
        return done("host share")
    if chip is not None:
        accepted, words, data = chip_verdict(faithful_copy(rewritten).to(torch.float32), target, chip)
        if not verdict.add("chip accepts", accepted, words, **data):
            return done("chip")
    changed = changed_callables(before, library_fingerprint())
    verdict.add("integrity after the checks", not changed, "untouched" if not changed else f"changed: {changed[:6]}")
    return done("all", complete=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--candidate", default="")
    parser.add_argument("--host-share-cap", type=float, default=0.55)
    parser.add_argument("--chip", default="")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    target = RepairTarget.from_json(json.loads(Path(args.target).read_text()))
    chip = json.loads(Path(args.chip).read_text()) if args.chip else None
    verdict, exc = guarded(lambda: run_gates(target, Path(args.candidate) if args.candidate else None,
                                             host_share_cap=args.host_share_cap, chip=chip))
    if exc is not None:  # a crash of the checker itself is recorded as such, never as a pass
        verdict = {"target": target.id, "ok": False, "checker_error": first_line(exc),
                   "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-3000:],
                   "gates": []}
    Path(args.out).write_text(json.dumps(verdict, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
