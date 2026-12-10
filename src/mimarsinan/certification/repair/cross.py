"""Many candidates against one target in one process: the trusted reference is built once, then every candidate runs
every gate on pristine copies (a rule written for one model, tried on another). A candidate that breaks the library
fails its integrity gate; the next one still starts from the same untouched reference.

usage: python -m mimarsinan.certification.repair.cross --target T.json --candidates C1.py C2.py ... --outdir DIR
       [--host-share-cap 0.55]
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
import warnings
from pathlib import Path
from typing import List, Optional

import torch

from mimarsinan.certification.repair.reference import trusted_reference
from mimarsinan.certification.repair.targets import RepairTarget
from mimarsinan.certification.repair.words import first_line
from mimarsinan.certification.repair.worker import run_gates
from mimarsinan.torch_mapping.conversion_probe import guarded


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--host-share-cap", type=float, default=0.55)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    target = RepairTarget.from_json(json.loads(Path(args.target).read_text()))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ref, exc = guarded(lambda: trusted_reference(target))
    for candidate in args.candidates:
        out = outdir / f"{Path(candidate).stem}.verdict.json"
        if exc is not None:
            verdict = {"target": target.id, "ok": False, "checker_error": first_line(exc), "gates": []}
        else:
            verdict, failure = guarded(lambda: run_gates(target, Path(candidate), host_share_cap=args.host_share_cap,
                                                         ref=ref))
            if failure is not None:
                verdict = {"target": target.id, "ok": False, "checker_error": first_line(failure), "gates": [],
                           "traceback": "".join(traceback.format_exception(type(failure), failure,
                                                                           failure.__traceback__))[-2000:]}
        assert verdict is not None, "run_gates returns a verdict or raises"
        out.write_text(json.dumps(verdict, indent=1, default=str))
        print(f"{Path(candidate).stem}: ok={verdict.get('ok')} stage={verdict.get('stage_reached')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
