""
from verify import *
bad = n = 0
for p in sorted(REC.glob(f"*_{sys.argv[1]}_*.json")):
    rec = json.loads(p.read_text())
    if rec["kind"] != "rule" or "off" not in rec: continue
    rule, net, seed, k = rec["rule"], rec["network"], rec["seed"], len(rec["refused"]); arm = ARMS[f"only/{rule}"]; d = draw(rule, net, seed, k); ref = reference(net, d["semantics"], d["relays"], d["dither"])
    with arm.mapped(), rule_off(arm): off = measure(*build(arm, d, net, True), net, ref, None, check=False, single=False)
    with arm.mapped(), arm.control().engaged(): on = measure(*build(None, d, net, False), net, ref, rec["on"]["images"], check=False, single=False)
    for q, new in (("off", off), ("on", on)):
        n += 1; same_ = (new["outputs_digest"], new["codes_differ"], new["correct"]) == (rec[q]["outputs_digest"], rec[q]["codes_differ"], rec[q]["correct"]); bad += not same_
        if not same_: print("differs", p.stem, q)
    if on["codes_differ"]: print("control differs from the reference", p.stem)
print(sys.argv[1], "runs", n, "that differ from the record", bad)
