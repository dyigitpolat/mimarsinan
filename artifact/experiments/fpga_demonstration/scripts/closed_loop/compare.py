""
import json
import os
import sys


def first_entry(preds, prefix):
    rows = [e for e in preds["entries"] if e["id"].startswith(prefix)]
    return sorted(rows, key=lambda e: e["made_at"])[0] if rows else None


def rel(pred, meas):
    return None if (pred is None or meas in (None, 0)) else pred / meas - 1.0


def main():
    here, outdir = sys.argv[1:3]
    preds = json.load(open(os.path.join(here, "predictions.json")))
    builds = []
    for name in ("stock_nc8", "stock_nc16", "stock_nc32", "wide_ce_nc4", "small_ce_nc16", "large_ce_nc2",
                 "small_ce_nc64", "stock_nc8_usp", "stock_nc16_usp", "stock_nc16_usp_slr1", "wide_ce_nc16",
                 "loop_n16_u16", "loop_n16_u8"):
        prefix = (f"w2-{name}" if name.startswith("loop")
                  else f"w1b-{name}" if (name.endswith("_usp") or name.endswith("_slr1") or name == "wide_ce_nc16")
                  else f"w1-{name}")
        e = first_entry(preds, prefix)
        v2 = next((x for x in preds["entries"] if x["id"] == f"{prefix}-v2"), None)
        if e is None:
            continue
        p = e["predicted"]
        row = {"design": name, "predicted_at": e["made_at"], "prediction_id": e["id"],
               "pred_unit_lut": p["fit"]["unit_lut"], "pred_unit_ff": p["fit"]["unit_ff"],
               "pred_unit_bram": p["fit"]["unit_bram_tiles"], "pred_p_close": p["timing"]["p_close"],
               "pred_closes": p["timing"]["closes"], "pred_wns_kernel_ns": p["timing"]["wns_kernel_ns"],
               "units": e["design"].get("units", 1)}
        if v2 and "fit" in v2["predicted"]:
            row.update({"v2_predicted_at": v2["made_at"], "v2_unit_lut": v2["predicted"]["fit"]["unit_lut"],
                        "v2_unit_ff": v2["predicted"]["fit"]["unit_ff"], "v2_unit_bram": v2["predicted"]["fit"]["unit_bram_tiles"],
                        "v2_p_close": v2["predicted"]["timing"]["p_close"]})
        elif v2:
            row.update({"v2_predicted_at": v2["made_at"], "v2_p_close": v2["predicted"]["timing"]["p_close"]})
        path = os.path.join(outdir, name, "parsed.json")
        if os.path.exists(path):
            o = json.load(open(path))
            row["measured_closed"] = o.get("closed")
            row["measured_did_not_meet_timing"] = o.get("did_not_meet_timing")
            t = o.get("timing", {})
            row["measured_wns_design_ns"] = (t.get("design") or {}).get("wns")
            row["measured_whs_design_ns"] = (t.get("design") or {}).get("whs")
            row["measured_wns_kernel_ns"] = (t.get("kernel_clock") or {}).get("wns")
            row["measured_whs_kernel_ns"] = (t.get("kernel_clock") or {}).get("whs")
            row["measured_timing_met"] = o.get("timing_met")
            if o.get("failure"):
                row["measured_failure"] = o["failure"]
            row["measured_bitstream_written"] = o.get("bitstream_written")
            units = (o.get("kernel_util") or {}).get("units") or {}
            if not units and o.get("units_total_from_device_minus_platform"):
                t = o["units_total_from_device_minus_platform"]
                n = row["units"]
                units = {f"odin_{i}": {k: t[k] / n for k in ("lut", "ff", "bram")} for i in range(n)}
                row["measured_resources_source"] = "routed device totals minus the platform (122,048 LUT, 165,421 FF, 198 BRAM)"
            elif units:
                row["measured_resources_source"] = "kernel_util_routed.rpt per compute unit"
            if units:
                n = len(units)
                mean = {k: sum(u[k] for u in units.values()) / n for k in ("lut", "ff", "bram")}
                row.update({"measured_units": n, "measured_unit_lut": mean["lut"], "measured_unit_ff": mean["ff"],
                            "measured_unit_bram": mean["bram"],
                            "err_unit_lut": rel(row["pred_unit_lut"], mean["lut"]),
                            "err_unit_ff": rel(row["pred_unit_ff"], mean["ff"]),
                            "err_unit_bram_tiles": row["pred_unit_bram"] - mean["bram"]})
                if row.get("v2_unit_lut"):
                    row.update({"v2_err_unit_lut": rel(row["v2_unit_lut"], mean["lut"]),
                                "v2_err_unit_ff": rel(row["v2_unit_ff"], mean["ff"]),
                                "v2_err_unit_bram_tiles": row["v2_unit_bram"] - mean["bram"]})
            row["closure_prediction_held"] = (None if row.get("measured_closed") is None
                                              else bool(row["pred_closes"]) == bool(row["measured_closed"]))
        builds.append(row)
    cards = []
    for path in sys.argv[3:]:
        for r in json.load(open(path)):
            cards.append(r)
    for r in cards:
        if r.get("pred_tpi_ms") is not None and r.get("tpi_ms"):
            r["err_tpi"] = rel(r["pred_tpi_ms"], r["tpi_ms"])
        if r.get("pred_device_ms") is not None and r.get("device_ms"):
            r["err_device"] = rel(r["pred_device_ms"], r["device_ms"])
    out = {"builds": builds, "cards": cards}
    json.dump(out, open(os.path.join(here, "comparison.json"), "w"), indent=1)
    for r in builds:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in cards:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
