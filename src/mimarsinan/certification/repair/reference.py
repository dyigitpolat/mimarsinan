"""The trusted part of a repair check: the target's reference, built before any candidate code runs.

The target is built (seed 0), copied to fp64 and randomized as the conversion probe randomizes its witness
(BatchNorm statistics, all-zero parameters). Its outputs on the probe's seeded, batch-one, escalated and intermediate
inputs are computed and fingerprinted. A second weight draw of the same model gives a second reference. The rewrite
later receives pristine copies (taken before any forward), so state a model caches in eval mode (an attention-bias
cache, for example) is never stale in one copy and fresh in the other.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Mapping

import torch
import torch.fx
import torch.nn as nn
import torch.nn.functional as F

import mimarsinan.torch_mapping.converter as converter
import mimarsinan.torch_mapping.value_parity.comparison as comparison
import mimarsinan.torch_mapping.value_parity.rounding as rounding
from mimarsinan.certification.repair.targets import RepairTarget, build_model
from mimarsinan.torch_mapping.conversion_probe import guarded
from mimarsinan.torch_mapping.value_parity.witness import (
    escalated_probe_inputs,
    faithful_copy,
    fp64_snapshot,
    intermediate_probe_inputs,
    probe_inputs,
    randomize_batchnorm_statistics,
    randomize_zero_parameters,
)

INPUT_SETS = ("seeded", "batch one", "escalated", "intermediate")
SECOND_DRAW_SEED = 7


def select_output(output: Any) -> torch.Tensor:
    """The compared tensor, by the conversion contract's rule (a tensor, the first tensor of a tuple or list), extended
    to a mapping: its first value in order."""
    if isinstance(output, Mapping) and output:
        output = next(iter(output.values()))
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"the model returned {type(output).__name__}, not a tensor, a tuple or list of tensors, or a "
                    "mapping of tensors")


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted({**dict(model.named_parameters()), **dict(model.named_buffers())}.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def outputs_digest(outputs: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in INPUT_SETS:
        digest.update(outputs[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def second_weight_draw(model: nn.Module, seed: int = SECOND_DRAW_SEED) -> nn.Module:
    """Every floating parameter drawn afresh (U(-b, b), b = 1/sqrt(fan in), vectors U(-0.2, 0.2)) and BatchNorm
    statistics redrawn: the same function at a second point of its weights, so a rewrite that bakes values in fails."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, param in model.named_parameters():
            if not param.is_floating_point() or param.numel() == 0:
                continue
            bound = 1.0 / math.sqrt(max(1, param.numel() // param.shape[0])) if param.dim() >= 2 else 0.2
            draw = torch.rand(param.numel(), generator=generator, dtype=torch.float64) * 2 * bound - bound
            param.copy_(draw.view(param.shape).to(param.dtype))
    randomize_batchnorm_statistics(model, seed=seed)
    return model


def trusted_reference(target: RepairTarget) -> Dict[str, Any]:
    """The reference and its pristine copies, the probe inputs, and the reference outputs with their fingerprints."""
    shape = tuple(target.input_shape)
    model = build_model(target)
    pristine = fp64_snapshot(model)
    del model
    randomize_batchnorm_statistics(pristine, seed=0)
    randomize_zero_parameters(pristine, seed=0)
    second_pristine = second_weight_draw(faithful_copy(pristine))
    reference, second = faithful_copy(pristine), faithful_copy(second_pristine)
    seeded = probe_inputs(shape, seed=1, batch=6)
    inputs = {"seeded": seeded, "batch one": seeded[:1].clone(),
              "escalated": escalated_probe_inputs(shape, seed=2, batch=6),
              "intermediate": intermediate_probe_inputs(shape, seed=3, batch=6)}
    with torch.no_grad():
        want = {key: select_output(reference(x)).detach().clone() for key, x in inputs.items()}
        want_second = select_output(second(inputs["seeded"])).detach().clone()
    return {"pristine": pristine, "second_pristine": second_pristine, "inputs": inputs, "want": want,
            "want_second": want_second, "state_digest": state_digest(pristine), "outputs_digest": outputs_digest(want)}


def library_fingerprint() -> Dict[str, int]:
    """Identities of the library callables the checks rely on: a candidate that patches one is caught."""
    found: Dict[str, int] = {}
    for prefix, namespace in (("F", F), ("torch", torch), ("Tensor", torch.Tensor), ("nn.Module", nn.Module),
                              ("fx.Tracer", torch.fx.Tracer), ("converter", converter), ("comparison", comparison),
                              ("rounding", rounding)):
        for name in dir(namespace):
            if name.startswith("__"):
                continue
            value, _ = guarded(lambda: getattr(namespace, name))
            if callable(value):
                found[f"{prefix}.{name}"] = id(value)
    for cls in (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.LayerNorm, nn.Sequential, nn.ModuleList):
        found[f"{cls.__name__}.forward"] = id(cls.forward)
    return found


def changed_callables(before: Dict[str, int], after: Dict[str, int]) -> List[str]:
    return sorted(k for k, v in before.items() if after.get(k) != v)


__all__ = ["INPUT_SETS", "changed_callables", "library_fingerprint", "outputs_digest", "second_weight_draw",
           "select_output", "state_digest", "trusted_reference"]
