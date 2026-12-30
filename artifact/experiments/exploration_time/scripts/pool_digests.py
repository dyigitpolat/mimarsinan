""
import sys, os, json, time
from pathlib import Path
T = Path(os.environ["T"]); ids = [int(i) for i in sys.argv[1].split(",")]; sys.argv = ["price.py", str(T / "tmp/none"), "0", str(T / "tmp/one.json")]
(T / "tmp/none").mkdir(exist_ok=True)
import klib, hashlib
sha = lambda x: hashlib.sha256(repr(x).encode()).hexdigest()[:16]
REQ = {r["id"]: r for r in json.loads((T / "out/pool_requests.json").read_text())}; P = {}
for i in ids:
    f = T / f"out/pool/{i}.json"
    if f.exists(): continue
    r = REQ[i]; a = r["arch"]
    if a not in P: P.clear(); P[a] = klib.Pricer(a); cen = {}
    p, tc = P[a], P[a].tc; C = [{"count": r["N"], "has_bias": True, "max_axons": r["axons"], "max_neurons": r["neurons"]}]; base = tc.platform(Path(r["row"]), cores=C, declare={**r["keys"], "carry_input_slots": 16}); g = (r["row"], r["axons"], bool(r["keys"].get("reduction_core_banks")))
    try:
        if g not in cen: c = tc.LD.shape_census(p.net, base); cen[g] = (c, tc.LD.packed_tiles(c, base))
        sch, mark = tc.schedule(p.net, cen[g][0], base, cen[g][1], 3000.0); o = dict(id=i, refusal=str(mark or sch.refusal)[:400]) if sch is None or sch.refusal is not None else dict(id=i, digest=sha((sch.noc.pass_programs, sch.noc.pass_placements)), passes=len(sch.noc.pass_programs))
    except Exception as x: o = dict(id=i, error=f"{type(x).__name__}: {x}"[:400])
    o["as_searched"] = o.get("passes") is not None and abs(o["passes"] - r["expect_passes"]) < .51; f.write_text(json.dumps(o)); print(i, a, o, flush=True)
