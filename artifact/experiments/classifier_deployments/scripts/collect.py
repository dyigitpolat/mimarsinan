""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT, DEST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); smoke = "--smoke" in sys.argv
C1 = json.loads((HERE.parent / "published_compilers" / "results.json").read_text()); ROSTER = json.loads((HERE / "roster.json").read_text())
events = [json.loads(l) for l in (OUT / "events.jsonl").read_text().splitlines()]
state = [e for e in events if e["event"] == "campaign"][-1]["state"]; key = state["files_sha256"][:16] + state["programs_sha256"][:16]
rows, stale = {}, []
for p in sorted((OUT / "rows").glob("*.json")):
    r = json.loads(p.read_text())
    if r.get("key") != key or not r.get("ended"): stale.append(p.stem); continue
    if r.get("fault"): continue
    rows[(r["kind"], r["network"], int(r["side"]))] = r


def mapped(r): return bool(r) and bool(next(iter((r.get("plan") or {}).values()), {}).get("mapped"))
def strict(r): return bool(r) and bool(((r.get("static") or {}).get("verified_for_every_input") or {}).get("theorem1"))
def equal(r): return bool(r) and (r.get("outputs") or {}).get("differing") == 0 and r["outputs"]["values"] > 0 and r["outputs"]["distinct"] > 1
def of(r): return "not run" if r is None else r["ended"] if r["ended"] != "complete" else "complete"


converts = [m for m in ROSTER if m["converts"]]; table = []
for m in converts:
    r = rows.get(("integer", m["network"], m["side"])); built = bool(r) and "built" in r
    table.append({"network": m["network"], "side": m["side"], "mapped": mapped(r), "built": built and r["built"]["equals_plan"], "verified": built and r["built"]["equals_plan"] and strict(r) and equal(r),
                  "proposition2": bool(r) and bool(((r.get("static") or {}).get("verified_for_every_input") or {}).get("proposition2")), "outputs_equal": equal(r), "end": of(r), "stopped_in": (r or {}).get("running"),
                  "why": (r or {}).get("error") or (r or {}).get("result") or next(iter(((r or {}).get("plan") or {}).values()), {}).get("refusal") or (((r or {}).get("static") or {}).get("open") or {}).get("theorem1"),
                  "plan": next(iter(((r or {}).get("plan") or {}).values()), None), "wall_s": (r or {}).get("wall_s"), "peak_gib": (r or {}).get("peak_gib")})
count = lambda k: sum(bool(t[k]) for t in table)
cores = {r["plan"]["generic"]["cores"] for k, r in rows.items() if k[0] == "integer" and mapped(r)}
done = all(t["end"] != "not run" for t in table) and len(table) == 78
slots = {"c6-mapped-cores": f"{cores.pop():,}" if len(cores) == 1 else None, "c6-mapped": count("mapped") if done else None, "c2-verified": count("verified") if done else None}
passes = sorted(t["plan"]["passes"] for t in table if t["mapped"])
classifiers = {"of": len(converts), "run": sum(t["end"] != "not run" for t in table), "mapped": count("mapped"), "built_as_planned": count("built"), "verified": count("verified"), "with_proposition_2": sum(t["verified"] and t["proposition2"] for t in table),
               "mapped_not_verified": {t["network"]: [t["end"], t["stopped_in"], str(t["why"])[:300]] for t in table if t["mapped"] and not t["verified"]}, "not_mapped": {t["network"]: [t["end"], str(t["why"])[:300]] for t in table if not t["mapped"] and t["end"] != "not run"},
               "passes": {"least": passes[0], "median": passes[len(passes) // 2], "most": passes[-1]} if passes else None}


sets, column = C1["sets"], {}
for name, members in sets.items():
    at = {}
    for m in members:
        side = 32 if name == "A" else 256 if m.startswith("swin_v2") else 224; r = rows.get(("real", m, side)); o = (r or {}).get("outputs") or {}
        accepted = bool(r) and bool(r.get("accepted")); compiled = accepted and mapped(r) and "built" in r and r["built"]["equals_plan"]
        computes = compiled and bool((r.get("own_check") or {}).get("passed")) and o.get("images") == 200 and o.get("within_1e5", 0) + o.get("within_1e5_in_float64", 0) == 200
        at[m] = {"accepted": accepted, "compiled": compiled, "computes": computes, "end": of(r), "stopped_in": (r or {}).get("running"), "why": (r or {}).get("error") or (r or {}).get("result"), "largest_relative_error": o.get("largest_relative_error"), "decided_in_float64": o.get("within_1e5_in_float64", 0),
                 "share_of_multiply_accumulates_on_cores": (lambda h: None if not h else h["onchip_macs"] / (h["onchip_macs"] + h["host_macs"]))((r or {}).get("host_census")),
                 "operations_on_the_host": ((r or {}).get("built") or {}).get("host_operations"), "passes": ((r or {}).get("built") or {}).get("passes")}
    ran = [m for m in at if at[m]["end"] != "not run"]; shares = sorted(v["share_of_multiply_accumulates_on_cores"] for v in at.values() if v["share_of_multiply_accumulates_on_cores"] is not None)
    column[name] = {"of": len(members), "run": len(ran), **{k: sum(v[k] for v in at.values()) for k in ("accepted", "compiled", "computes")}, "complete": len(ran) == len(members),
                    "accepted_not_computing": {m: [v["end"], v["stopped_in"], str(v["why"])[:300]] for m, v in at.items() if v["accepted"] and not v["computes"]}, "not_accepted": [m for m in ran if not at[m]["accepted"]],
                    "largest_relative_error": max((v["largest_relative_error"] for v in at.values() if v["largest_relative_error"] is not None), default=None),
                    "median_share_of_multiply_accumulates_on_cores": shares[len(shares) // 2] if shares else None, "networks": at}


nr = {m["network"]: rows.get(("neurram", m["network"], m["side"])) for m in ROSTER}
census = {"cores": 48, "of": sum(m["converts"] for m in ROSTER), "run": sum(r is not None for r in nr.values()), "mapped_of_the_converted": sum(mapped(nr[m["network"]]) for m in ROSTER if m["converts"]),
          "rejected": {n: (next(iter((r.get("plan") or {}).values()), {}).get("refusal") or {"name": r["ended"], "reason": str(r.get("error"))[:300]}) for n, r in nr.items() if r is not None and not mapped(r)},
          "undecided_conversions_that_map": [m["network"] for m in ROSTER if not m["converts"] and mapped(nr[m["network"]])], "passes": {n: next(iter(r["plan"].values()))["passes"] for n, r in nr.items() if mapped(r)}}
ends = collections.Counter(r["ended"] for r in rows.values())
complete = {"classifiers": done, "comparison": all(v["complete"] for v in column.values()), "neurram": len(nr) == 80 and all(r is not None for r in nr.values())}
record = not smoke and bool(state["tag"].startswith("tcad-rework-freeze")) and not state["changed"] and all(complete.values())
data = {"record": record, "complete": complete, "code": state, "rows": len(rows), "rows_of_other_code_or_unfinished": stale, "ends": dict(ends), "slots": slots, "classifiers": classifiers, "comparison_column": column, "neurram_census": census, "classifier_table": table,
        "protocol_sha256": (HERE / "PROTOCOL.sha256").read_text().split()[0] if (HERE / "PROTOCOL.sha256").exists() else None}
DEST.write_text(json.dumps(data, indent=1, default=str))
print("record" if record else "NOT A RECORD", "| slots", slots, "| classifiers", {k: classifiers[k] for k in ("run", "mapped", "built_as_planned", "verified")},
      "| column", {k: (v["run"], v["accepted"], v["compiled"], v["computes"]) for k, v in column.items()}, "| NeuRRAM", census["run"], census["mapped_of_the_converted"], "| ends", dict(ends), "| complete", complete, "| ->", DEST)
