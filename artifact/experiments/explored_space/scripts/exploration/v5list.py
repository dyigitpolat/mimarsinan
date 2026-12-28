""
import sys; from lib import *
out = {}
for net in sys.argv[2:]:
    C = Case(net, TRAINED_CHIP); core = C.spec["cores"][0]; big = C.census(UNBOUNDED); L = loaded(C.plan(big, UNBOUNDED, "shared")); rows = out[net] = []
    for n, labels in core_counts(L["cores_loaded"], big.logical_cells, core["max_axons"] * core["max_neurons"], int(core["count"]), net).items():
        try: c = C.census(n)
        except Refused as e: rows.append([n, labels, "refused", e.mark["reason"][:160]]); continue
        seen = {}
        for o in orders_at(net, labels):
            try: s = C.plan(c, n, o)
            except Refused as e: rows.append([n, labels, o, "refused", e.mark["reason"][:160]]); continue
            seen[o] = content_of(s); P = loaded(s); rows.append([n, labels, o, digest_of(s), P["passes"], P["loading_passes"], "same as shared" if o == "turn" and seen.get("shared") == seen[o] else ""]); print(net, rows[-1], flush=True)
    good = [r for r in rows if "refused" not in r and r[-1] != "same as shared"]; print(net, "configurations", len(good), "distinct programs", len({r[3] for r in good}), "refused", [r for r in rows if "refused" in r], flush=True)
    write_json(sys.argv[1], out)
