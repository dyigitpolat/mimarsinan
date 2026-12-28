""
import argparse, hashlib, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from nets import *
os.environ["K"] = str(R / "priced_results"); os.environ.setdefault("OUT", str(PB / "tmp")); sys.path[:0] = [str(R / "priced_results/scripts"), str(Path(os.environ["WT"]) / "scripts")]
import klib
from price40 import P40


def writes(passes, platform):
    from mimarsinan.deployment_record.introspection import scaling_ladder_reading as reading
    n, size, (most, _source) = reading.period_writes(passes, platform, platform.get("weight_bits"))
    return {"writing_passes_per_batch": int(n), "written_bytes_per_batch": float(size), "most_writes_of_a_cell": float(most)}


def period_rows(passes):
    ""
    r = passes.rows
    return {"passes": len(r), "tiles": [len(q.core_cells) for q in r], "cells": [int(sum(q.core_cells)) for q in r], "written": [[i for i in range(len(q.core_cells)) if not q.resident and i not in q.marks] for q in r]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--net", choices=list(NETS), required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    doc, path, digest, man = document(a.net, 1); pc = doc["platform_constraints"]; B = NETS[a.net][4]; P = P40(NETS[a.net][6]); tc = P.tc
    decl = {k: v for k, v in pc.items() if k not in ("target", "target_overrides", "quantizer_state")}; decl["carry_input_slots"] = 16; C = pc["target_overrides"]["cores"]["value"]; assert C[0]["count"] == NETS[a.net][3]
    base = tc.platform(klib.ROW, cores=C, declare=decl); cen = tc.LD.shape_census(P.net, base); sch, mark = tc.schedule(P.net, cen, base, tc.LD.packed_tiles(cen, base), 3000.0)
    if sch is None or sch.refusal is not None: raise SystemExit(f"REFUSED: {mark or sch.refusal}")
    keys = {k: v for k, v in decl.items() if k != "carry_input_slots"}; price = P.price(keys, [("study", "none"), ("g22", "host")], cores=C[0]["count"], ks=[k for k in (1, 16, 64) if k % B == 0], budget=3000.0); carry = {k: int(v) for k, v in (sch.facts.carry or {}).items() if isinstance(v, (int, float))}; bits = int(base.get("activation_bits") or 4)
    o = dict(net=a.net, network=NETS[a.net][0], document=str(path), document_sha256=digest, commit=klib.commit(), manifest_expected=man["expected"], rows=period_rows(sch.facts.passes), writes=writes(sch.facts.passes, base), buffer_need_B=price.get("peak_B"), live_values_B=-(-carry["peak_live_bytes"] * bits // 8), carry=carry,
             price={k: {q: v.get(q) for q in ("t_us", "e_uJ", "passes", "written", "refused", "refusal", "area_mm2")} for k, v in price["k"].items()}, refusal=price.get("refusal") or price.get("error"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(o)); print(json.dumps({k: v for k, v in o.items() if k != "rows"}, indent=0)[:3000]); return 0


if __name__ == "__main__": sys.exit(main())
