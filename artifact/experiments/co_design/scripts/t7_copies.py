""
import json, sys; from pathlib import Path
O = Path(sys.argv[1]); F = json.loads((O / "FRONTS.json").read_text())["fronts"]; HR = json.loads(Path("records/06_build/headline_v46/headline_rules.json").read_text()); SZ = {m["arch"]: m["census_params"] for m in HR["members"]}; out = {}
for rd in ("main", "with a partition key (rewriting only)"):
    for K in ("K64", "K16", "K1"):
        for ax, k in (("energy", "energy_uJ"), ("time", "time_us")):
            b = {}
            for side in ("load_once", "rewriting"):
                for g in ("front", "off_the_front"):
                    for m in F[rd][K]["one"][ax][side][g]:
                        if m["arch"] in SZ and (m["arch"] not in b or m[k] < b[m["arch"]][0]): b[m["arch"]] = (m[k], m["accuracy"])
            o = sorted(b, key=SZ.get); picks, top = [], 0
            for a in o:
                if b[a][1] > top: picks.append(a); top = b[a][1]
            r = dict(targets=len(b), pooled=[], pick=[])
            for t in sorted(v[1] for v in b.values()):
                J = min(v[0] for v in b.values() if v[1] >= t); P = min(b[a][0] for a in picks if b[a][1] >= t); a = next(a for a in o if b[a][1] >= t)
                if P > J * (1 + 1e-9): r["pooled"].append([t, P / J - 1])
                if b[a][0] > J * (1 + 1e-9): r["pick"].append([t, a, b[a][0] / J - 1])
            out[f"{rd}|{K}|{ax}"] = r
(O / "t7_copies.json").write_text(json.dumps(dict(record=False, note="targets: the accuracies of the 11 networks", cells=out), indent=1)); print({k: (len(v["pooled"]), [(p[0], round(100 * p[2], 1)) for p in v["pick"]]) for k, v in out.items()})
