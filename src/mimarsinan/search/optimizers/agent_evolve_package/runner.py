"""The package side of the bridge: runs in the environment where the optimizer package is installed.

Standalone on purpose: it imports the standard library, pydantic and the package only, never the toolchain, because
the package pins its own pydantic and pydantic-ai versions and the toolchain's environment holds others. The
toolchain process starts this file with that environment's interpreter, hands it a JSON spec (the typed space of
``space.TypedSpace.to_spec``) and answers its requests over two pipes:

    child -> parent (fd ``--req-fd``):  {"op": "validate"|"evaluate", "id": n, "identity": {...}, "origin": str}
                                        {"op": "done", "result": path}
    parent -> child (stdin):            {"id": n, "ok": bool, "message": str, "phase": str,
                                         "objectives": {...}, "violation": float, "violation_terms": {...}}

The arm is the package's own entry point, ``optimize(problem, budget=B, seed=s, stack="v100")`` in its default
configuration ("agent_evolve"), or a named callable ``path.py:function(problem, budget, seed, out_dir) -> dict`` for a
comparison arm on the same problem object. The budget counts distinct evaluations: ``materialize`` returns the
candidate's identity (its relevant loci), so equal designs are charged once.

    python runner.py --spec SPEC.json --out OUT_DIR --budget B --seed S --req-fd FD [--arm NAME] [--model ROUTE]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, Literal, Optional

from pydantic import Field, create_model


class Channel:
    """Requests out on a pipe, replies in on stdin, one JSON line each, in order."""

    def __init__(self, req_fd: int):
        self.out = os.fdopen(req_fd, "w", buffering=1)
        self.inp = sys.stdin
        self.n = 0

    def ask(self, op: str, **payload: Any) -> Dict[str, Any]:
        self.n += 1
        self.out.write(json.dumps({"op": op, "id": self.n, **payload}, default=str) + "\n")
        self.out.flush()
        line = self.inp.readline()
        if not line:
            raise SystemExit("the toolchain side closed the channel")
        reply = json.loads(line)
        if reply.get("id") != self.n:
            raise SystemExit(f"reply {reply.get('id')} answers no request (expected {self.n})")
        return reply

    def done(self, path: str) -> None:
        self.out.write(json.dumps({"op": "done", "result": path}) + "\n")
        self.out.flush()


def candidate_model(spec: Dict[str, Any]):
    fields = {}
    for lad in spec["ladders"]:
        values = tuple(lad["values"])
        fields[lad["name"]] = (Literal[values], Field(..., description=lad["description"]))  # type: ignore[valid-type]
    model = create_model("Candidate", **fields)
    model.__doc__ = spec.get("prose") or None
    return model


def build_problem(spec: Dict[str, Any], channel: Channel, model: Any):
    from agent_evolve import ObjectiveSpec, ValidationOutcome  # pyright: ignore[reportImplicitRelativeImport, reportAttributeAccessIssue, reportMissingImports]  # the AgentEvolve package, importable only under its own interpreter
    from agent_evolve.session.evaluate import charge_origin  # pyright: ignore[reportImplicitRelativeImport, reportAttributeAccessIssue, reportMissingImports]  # the AgentEvolve package, importable only under its own interpreter

    ladders = spec["ladders"]
    by_name = {lad["name"]: lad for lad in ladders}

    def relevant(config: Dict[str, Any], name: str) -> bool:
        cond = by_name[name].get("relevant_when")
        if not cond:
            return True
        return relevant(config, cond[0]) and config.get(cond[0]) in cond[1]

    def identity(config: Dict[str, Any]) -> Dict[str, Any]:
        return {lad["name"]: config[lad["name"]] for lad in ladders if relevant(config, lad["name"])}

    replies: Dict[str, Dict[str, Any]] = {}

    def key_of(config: Dict[str, Any]) -> str:
        return json.dumps(identity(config), sort_keys=True)

    fixed_text = "; ".join(f"{k} = {json.dumps(v)}" for k, v in (spec.get("fixed") or {}).items())

    class BridgeProblem:
        candidate_model = model
        objectives = [ObjectiveSpec(o["name"], o["goal"], description=o.get("description") or None)
                      for o in spec["objectives"]]

        def search_space_description(self) -> str:
            text = spec.get("prose") or ""
            if fixed_text:
                text += f"\n\nFixed by the run (not searched): {fixed_text}."
            return text

        def seeds(self):
            return [dict(s) for s in spec.get("seeds") or ()]

        def validate(self, config):
            reply = channel.ask("validate", identity=identity(dict(config)))
            if reply.get("ok"):
                return ValidationOutcome(True)
            return ValidationOutcome(False, reply.get("phase") or "constraint", reply.get("message") or "refused")

        def materialize(self, config):
            return identity(dict(config))

        def evaluate(self, artifact):
            reply = channel.ask("evaluate", identity=dict(artifact), origin=charge_origin())
            replies[json.dumps(dict(artifact), sort_keys=True)] = reply
            if not reply.get("ok"):
                raise ValueError(reply.get("message") or "refused by the evaluator")
            return {k: float(v) for k, v in reply["objectives"].items()}

        def violation(self, config, objectives):
            reply = replies.get(key_of(dict(config)))
            if reply is None:
                return None
            v = reply.get("violation")
            return None if v is None else float(v)

        def violation_terms(self, config, objectives):
            reply = replies.get(key_of(dict(config)))
            return None if reply is None else dict(reply.get("violation_terms") or {})

    if spec.get("evaluation"):
        BridgeProblem.evaluate.__doc__ = spec["evaluation"]
    return BridgeProblem()


def load_arm(name: str):
    path, _, func = name.rpartition(":")
    mod_spec = importlib.util.spec_from_file_location("bridge_arm", path)
    if mod_spec is None or mod_spec.loader is None:
        raise ValueError(f"comparison arm {name!r}: no module can be loaded from {path!r}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, func)


def candidate_row(c: Any) -> Dict[str, Any]:
    return {"configuration": dict(getattr(c, "configuration", {}) or {}),
            "objectives": dict(getattr(c, "objectives", {}) or {})}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--req-fd", type=int, required=True)
    ap.add_argument("--arm", default="agent_evolve")
    ap.add_argument("--model", default=None)
    ap.add_argument("--v100-config", default=None, help="JSON object passed as v100_config (default: none)")
    a = ap.parse_args(argv)
    spec = json.load(open(a.spec))
    os.makedirs(a.out, exist_ok=True)
    channel = Channel(a.req_fd)
    problem = build_problem(spec, channel, candidate_model(spec))
    started = time.time()
    summary: Dict[str, Any] = {"arm": a.arm, "seed": a.seed, "budget": a.budget}
    if a.arm == "agent_evolve":
        from agent_evolve import optimize, __version__  # pyright: ignore[reportImplicitRelativeImport, reportAttributeAccessIssue, reportMissingImports]  # the AgentEvolve package, importable only under its own interpreter
        from agent_evolve.policies.semantics import domain_card  # pyright: ignore[reportImplicitRelativeImport, reportAttributeAccessIssue, reportMissingImports]  # the AgentEvolve package, importable only under its own interpreter

        with open(os.path.join(a.out, "card.txt"), "w") as fh:
            fh.write(domain_card(problem))
        kwargs: Dict[str, Any] = {"budget": a.budget, "seed": a.seed, "stack": "v100"}
        if a.model:
            kwargs["model"] = a.model
        if a.v100_config:
            kwargs["v100_config"] = json.loads(a.v100_config)
        result = optimize(problem, **kwargs)
        summary.update(package_version=__version__, evaluations=getattr(result, "evaluations", None),
                       best=candidate_row(result.best) if getattr(result, "best", None) else None,
                       pareto_front=[candidate_row(c) for c in result.pareto_front or ()],
                       provider_usage=getattr(result, "provider_usage", None))
        with open(os.path.join(a.out, "history.json"), "w") as fh:
            json.dump(getattr(result, "history", None), fh, default=str)
    else:
        arm = load_arm(a.arm)
        summary.update(arm_result=arm(problem, a.budget, a.seed, a.out))
    summary["wall_s"] = time.time() - started
    path = os.path.join(a.out, "result.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    channel.done(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
