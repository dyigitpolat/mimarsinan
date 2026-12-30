""
import argparse, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
from nets import *
def writes(passes, platform):
    from mimarsinan.deployment_record.introspection import scaling_ladder_reading as reading
    n, size, (most, _source) = reading.period_writes(passes, platform, platform.get("weight_bits")); return {"writing_passes_per_batch": int(n), "written_bytes_per_batch": float(size), "most_writes_of_a_cell": float(most)}
def period_rows(passes):
    ""
    r = passes.rows; seen = {}
    return {"passes": len(r), "tiles": [len(q.core_cells) for q in r], "cells": [int(sum(q.core_cells)) for q in r], "written": [[i for i in range(len(q.core_cells)) if not q.resident and i not in q.marks] for q in r], "intervals": [seen.setdefault((q.segment_index, q.interval), len(seen)) for q in r]}
def overlap_digest(s):
    ""
    import hashlib; d = lambda x: hashlib.sha256(json.dumps(x).encode()).hexdigest(); w = [list(x) for x in s.writes]
    return dict(loads=len(s.loads), intervals=sum(map(len, s.loads)), writes=len(w), bytes_beside=sum(x[2] for x in w if x[6]), bytes_alone=sum(x[2] for x in w if not x[6]), sha256_intervals=d([[list(i) for i in l] for l in s.loads]), sha256_cores=d([list(c) for c in s.cells]), sha256_writes=d(w))
def main():
    import klib; from price40 import P40
    ap = argparse.ArgumentParser(); ap.add_argument("--net", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=1); a = ap.parse_args(); doc, path, digest, man = document(a.net, a.seed); pc = doc["platform_constraints"]; P = P40(NETS[a.net][5]); tc = P.tc; B = man["expected"]["inputs_per_run"]
    decl = {k: v for k, v in pc.items() if k not in ("target", "target_overrides", "quantizer_state")}; decl["carry_input_slots"] = 16; over = man["expected"]["overlap"]; decl.update({"inference_batch_K": 64} if over else {}); C = pc["target_overrides"]["cores"]["value"]
    base = tc.platform(klib.ROW, cores=C, declare=decl); cen = tc.LD.shape_census(P.net, base); sch, mark = tc.schedule(P.net, cen, base, tc.LD.packed_tiles(cen, base), 3000.0)
    if sch is None or sch.refusal is not None: raise SystemExit(f"REFUSED: {mark or sch.refusal}")
    store = "none" if man["expected"]["writing_passes_per_batch"] == 0 else "one"; price = P.price({k: v for k, v in decl.items() if k not in ("carry_input_slots", "inference_batch_K")}, [("study", store)], cores=C[0]["count"], ks=[k for k in (1, 16, 64) if k % B == 0], budget=3000.0); carry = {k: int(v) for k, v in (sch.facts.carry or {}).items() if isinstance(v, (int, float))}; bits = int(base.get("activation_bits") or 4)
    from mimarsinan.deployment_record.build.program_census.overlap_schedule import overlap_schedule; s = overlap_schedule(sch.facts.passes, base) if over else None; overlap = s and overlap_digest(s); beside = -(-carry["onchip_peak_beside_elements"] * bits // 8) if over else None
    o = dict(net=a.net, overlap=overlap, buffer_need_beside_B=beside, price_64=next([v["t_us"][1], v["e_uJ"][1]] for k, v in price["k"].items() if k.endswith("|64")), document=str(path), document_sha256=digest, commit=klib.commit(), manifest_expected=man["expected"], rows=period_rows(sch.facts.passes), schedule_census=sch.noc.schedule_census, writes=writes(sch.facts.passes, base), buffer_need_B=price.get("peak_B"), live_values_B=-(-carry["peak_live_bytes"] * bits // 8), price={k: {q: v.get(q) for q in ("t_us", "e_uJ", "passes", "written", "refused")} for k, v in price["k"].items()}, refusal=price.get("refusal") or price.get("error"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(o)); print(json.dumps({k: v for k, v in o.items() if k != "rows"}, indent=0)[:2500])
if __name__ == "__main__": main()
