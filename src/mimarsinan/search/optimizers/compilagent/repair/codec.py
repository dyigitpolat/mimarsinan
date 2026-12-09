"""The repair codec: how every compilagent archetype asks for, parses and feeds back a repair candidate.

A candidate is one Python module that defines ``rewrite(model) -> nn.Module``. The protocol topology of each archetype
(serial refinement, best-of-N, evolution, bandit, CASCADE) is compilagent's own and stays unchanged. This codec
supplies the words: the task (the stop of the unmodified model and the source code at the stop), what the toolchain
converts (read from its own tables), the rules the lint enforces, and the verdict of every gate after a run. It is
registered for the backend id ``mimarsinan_source`` through compilagent's codec hook.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from compilagent.integrations.archetype_harnesses import register_codec
from compilagent.integrations.archetype_harnesses.cascade import normalize_module_source

from mimarsinan.torch_mapping.representability_analyzer import CONVERTIBLE_CALL_METHODS

BACKEND_ID = "mimarsinan_source"

EXEMPLAR = """
Example of a complete repair module in the required format (for another model, whose blocks called
torch.chunk and whose forward returned a dictionary):
```python
import torch
import torch.nn as nn


class SlicedGate(nn.Module):
    \"\"\"Same function as the original block, with static slices in place of torch.chunk(x, 2, dim=1) (a tuple
    the toolchain cannot convert). Reuses the block's own submodule, so its weights stay the model's weights.\"\"\"

    def __init__(self, block):
        super().__init__()
        self.proj = block.proj
        self.half = block.proj.in_features

    def forward(self, x):
        return self.proj(x[:, : self.half]) * torch.sigmoid(x[:, self.half :])


class FirstValue(nn.Module):
    \"\"\"Returns the tensor the model's output dictionary holds first.\"\"\"

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]


def replace_all(module, cls, make):
    for name, child in list(module.named_children()):
        if isinstance(child, cls):
            setattr(module, name, make(child))
        else:
            replace_all(child, cls, make)
    return module


def rewrite(model):
    gate_class = type(model.blocks[0].gate)  # every instance of that class, wherever it sits
    replace_all(model, gate_class, SlicedGate)
    return FirstValue(model)
```
"""


def toolchain_notes() -> str:
    """What the conversion accepts, read from the toolchain's own tables (not restated by hand)."""
    methods = ", ".join(sorted(m for m in CONVERTIBLE_CALL_METHODS if not m.startswith("__")))
    return (
        "How the toolchain converts a model: it traces forward() symbolically with torch.fx (module calls are "
        "inlined; Python control flow on tensor values or traced shapes, iteration over a tensor, len() or int() of "
        "a traced size, and extra forward arguments cannot be traced), then maps every traced operation to a "
        "conversion rule. Weight layers (Linear, Conv2d with groups=1) run on the chip's cores; grouped convolutions "
        "and other operations without a core rule run on the host CPU. Tensor methods with a dedicated rule: "
        f"{methods}; other tensor methods convert only if a torch function of the same name has a rule. Operations "
        "that return tuples (split, chunk, unbind, max with indices) are refused: use slicing or narrow. In-place "
        "methods (add_, mul_) and dtype or device casts (.to, .float, .type) are refused: use out-of-place forms and "
        "drop casts (the model runs in float64). The batch axis must stay the leading axis: never fold windows, "
        "patches or heads into the batch axis (keep them as extra axes and use matmul or einsum-free reshapes that "
        "keep the batch axis first). A module called at two places of the graph is refused (call-site weight "
        "sharing): call each module once, or give each site its own module that reuses the same parameters only if "
        "they are not shared."
    )


RULES = (
    "Rules (an AST lint enforces them before anything runs):\n"
    "- Allowed imports: torch (and its submodules), timm, torchvision, math, typing, collections, functools, "
    "itertools, operator, copy, types, dataclasses.\n"
    "- Forbidden: file, process or network access, eval/exec/compile/__import__/globals/vars, dunder attributes "
    "that reach outside the module (__globals__, __builtins__, __subclasses__, __bases__, __mro__, __code__; "
    "__class__, __dict__ and __get__ are allowed), private attributes of torch/timm/torchvision, assigning into or "
    "patching a "
    "library module or class (change only the model's own instances: replace submodules, or define new nn.Module "
    "subclasses), calls that change global torch state (manual_seed, set_default_dtype, load, save).\n"
    "- Keep the model's own parameters: reuse its submodules and tensors, or derive new parameters from them inside rewrite() (folding a weight transform into a plain layer is allowed). Never hard-code values and never "
    "draw new random weights: the checker runs rewrite() again on the same model with other weights.\n"
    "- Output exactly ONE fenced python code block with the full module, nothing else."
)

VERIFICATION = (
    "How a candidate is verified (by the toolchain, outside your code, in a separate process): the lint; "
    "rewrite(model) runs; the result traces; it equals the ORIGINAL model in float64 within the conversion test's "
    "bound (about 1e-13 relative error) on seeded inputs at magnitudes 1, 3, 10, 30 and 100 and at a second draw of "
    "the weights; the toolchain's own conversion test passes on it; the converted program's outputs equal the "
    "ORIGINAL model's; at most {cap:.0%} of the multiply-accumulates run on the host CPU. Each gate answers in words; "
    "the first failing gate ends the check."
)


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return max(blocks, key=len).strip() if blocks else None


def normalize_source(source: str) -> str:
    return normalize_module_source(source)


STRATEGY_ARMS: Tuple[Tuple[str, str], ...] = (
    ("wrap", "Wrap the whole model in a new nn.Module whose forward re-implements the model's forward in a "
             "traceable form, calling the model's own submodules."),
    ("replace_blocks", "Replace every instance of the block class that holds the refused operation by an "
                       "equivalent nn.Module that reuses the block's submodules and parameters."),
    ("static_shapes", "Compute every shape, size, window or padding at rewrite time from the known input shape "
                      "and the modules' attributes, and use those integers in forward instead of shape checks."),
    ("functional_forms", "Replace each refused operation by an equivalent sequence of supported operations "
                         "(slicing for split/chunk/unbind, out-of-place arithmetic for in-place methods, "
                         "reshape and permute that keep the batch axis first)."),
)


def _gate_lines(result: Dict[str, Any]) -> str:
    text = str(result.get("compile_diagnostics") or "")
    for warning in result.get("compile_warnings") or []:
        if str(warning) not in text:
            text += "\n" + str(warning)
    return text.strip()


class RepairCodec:
    """``CandidateCodec`` of compilagent's archetype harnesses for model-repair candidates."""

    name = "repair"
    retry_format_message = "Output exactly one fenced python code block with the full module that defines rewrite."
    missing_candidate_feedback = (
        "Your previous reply contained no python code block. Output exactly one fenced python code block.")
    novelty_feedback = (
        "Novelty filter: that module is identical (modulo comments and whitespace) to a candidate already REJECTED "
        "in this episode. Propose a structurally different repair.")
    propose_instruction = (
        "\nPropose the next repair. Output exactly ONE fenced python code block with the full module, nothing else.")
    strategy_arms = STRATEGY_ARMS

    def extract(self, text: str) -> str | None:
        return extract_code(text)

    def propose_args(self, candidate: str, *, description: str) -> Dict[str, Any]:
        return {
            "interventions": [{"target_kind": "source_replace", "target_selector": "model_rewrite",
                               "payload": {"module_source": candidate}, "rationale": description}],
            "description": description, "expected_effect": "",
        }

    def normalize(self, candidate: str) -> str:
        return normalize_source(candidate)

    def rejection_feedback(self, error: str) -> str:
        return (f"Your module was refused before any check ran: {error}\n"
                "Fix it and output the full corrected module in one python code block.")

    def feedback_for_run_result(self, result: Dict[str, Any]) -> str:
        words = _gate_lines(result)
        if result.get("successful"):
            return ("Your repair PASSES every gate:\n" + words + "\nIf you are asked for another candidate, "
                    "make the same repair simpler or more general (one rule for every instance of a block class).")
        return ("Your repair did NOT pass. The checker's verdict, gate by gate:\n" + words +
                "\nFix the first failing gate and output the full corrected module in one python code block.")

    # ---- prompts

    def base_prompt(self, context: Dict[str, Any]) -> str:
        return (
            "You repair a PyTorch model so that a neural-network deployment toolchain can convert it, without "
            "changing what the model computes.\n\n"
            f"{context.get('task_description', '')}\n\n"
            "Source code at the stop (read only, from the model's library):\n"
            f"{context.get('reference_source', '')}\n\n"
            f"{toolchain_notes()}\n\n"
            "Write a Python module that defines\n\n    def rewrite(model: torch.nn.Module) -> torch.nn.Module\n\n"
            "`model` is the unmodified model instance (eval mode, float64, weights already set). Return a module "
            "that computes the same function (the same output tensor, same shape, for every input of the given "
            "shape and for any weights) in a form the toolchain can trace and convert. If the model returns a "
            "dictionary or a tuple, return the tensor the checker compares: the dictionary's first value or the "
            "tuple's first element.\n\n"
            f"{RULES}\n\n{context.get('verification', '')}\n{EXEMPLAR}"
        )

    def menu_dropout_prompt(self, context: Dict[str, Any], *, rng: Any, keep_probability: float = 0.5) -> str:
        kept = [text for _, text in STRATEGY_ARMS if rng.random() < keep_probability]
        if not kept:
            kept = [rng.choice(STRATEGY_ARMS)[1]]
        return self.base_prompt(context) + "\nConsider especially these repair directions:\n" + "\n".join(
            f"- {item}" for item in kept) + "\n"

    def contrastive_pair_prompt(self, context: Dict[str, Any], *, best: Any, divergent: Any, mode: str) -> str:
        def show(entry: Any) -> str:
            source = getattr(entry, "source", None) or str(entry)
            return f"```python\n{source}\n```\nVerdict: {getattr(entry, 'summary', '')}"

        return (self.base_prompt(context) + "\nTwo earlier candidates of this episode, with their verdicts. Combine "
                "what worked and avoid what failed:\n\nCandidate A:\n" + show(best) + "\n\nCandidate B:\n" +
                show(divergent) + self.propose_instruction)

    def strategy_prompt(self, context: Dict[str, Any], *, incumbent: str, incumbent_speedup: float,
                        strategy_text: str) -> str:
        return (self.base_prompt(context) + f"\nThe best candidate so far:\n```python\n{incumbent}\n```\n"
                f"Repair direction for this attempt: {strategy_text}" + self.propose_instruction)

    def incumbent_seed(self, context: Dict[str, Any]) -> str:
        return "def rewrite(model):\n    return model\n"

    def incumbent_block(self, incumbent: Any, *, last_delta_pct: float | None) -> str:
        if incumbent is None:
            return "\nNo candidate of this episode has passed every gate yet.\n"
        return (f"\nThe best candidate so far ({getattr(incumbent, 'summary', '')}):\n```python\n"
                f"{getattr(incumbent, 'source', incumbent)}\n```\n")

    def plan_prompt(self, context_block: str) -> str:
        return (context_block + "\nFirst, write a short plan (at most 8 lines, no code): which operations stop the "
                "conversion, and what equivalent traceable form replaces each, reusing which submodules.")

    def implement_prompt(self, context_block: str, plan: str) -> str:
        return context_block + f"\nYour plan:\n{plan}\n\nNow implement it." + self.propose_instruction

    def judge_prompt(self, task_description: str, candidates: List[Tuple[str, str]]) -> str:
        listing = "\n\n".join(f"Candidate {cid}:\n```python\n{src}\n```" for cid, src in candidates)
        return (f"{task_description}\n\nRank these repair candidates from most to least likely to pass every gate "
                f"(same function as the original, traceable, convertible).\n\n{listing}\n\nAnswer with a JSON list "
                "of candidate ids, best first, and nothing else.")


REPAIR_CODEC = RepairCodec()


def register() -> None:
    """Bind the repair codec to the ``mimarsinan_source`` backend in compilagent's codec registry."""
    register_codec(BACKEND_ID, REPAIR_CODEC)


__all__ = ["BACKEND_ID", "REPAIR_CODEC", "RepairCodec", "register", "toolchain_notes"]
