""
import glob
import json
import os
import re
import sys


def kernel_util(text):
    out = {"units": {}}
    for line in text.splitlines():
        m = re.match(r"^\|\s*(\S[^|]*?)\s*\|\s*(\d+)\s*\[[^]]*\]\s*\|\s*(\d+)\s*\[[^]]*\]\s*\|\s*(\d+)\s*\[[^]]*\]\s*\|\s*(\d+)\s*\[", line)
        if not m:
            continue
        name, lut, lutmem, reg, bram = m.group(1), *map(int, m.groups()[1:])
        row = {"lut": lut, "lut_as_mem": lutmem, "ff": reg, "bram": bram}
        if name == "Platform":
            out["platform"] = row
        elif re.match(r"odin_\d+$", name):
            out["units"][name] = row
    return out


def timing(text):
    res = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("WNS(ns)") and "TNS(ns)" in line and "design" not in res:
            vals = lines[i + 2].split()
            res["design"] = {"wns": float(vals[0]), "tns": float(vals[1]), "setup_failing": int(vals[2]),
                             "whs": float(vals[4]), "ths": float(vals[5]), "hold_failing": int(vals[6])}
    m = re.search(r"Intra Clock Table.*?\n(.*?)\n\n\n", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            parts = line.split()
            if parts and parts[0] == "io_clk_freerun_00_clk_p" and len(parts) >= 9:
                try:
                    res["kernel_clock"] = {"wns": float(parts[1]), "tns": float(parts[2]), "setup_failing": int(parts[3]),
                                           "setup_endpoints": int(parts[4]), "whs": float(parts[5]), "ths": float(parts[6]),
                                           "hold_failing": int(parts[7])}
                except ValueError:
                    pass
                break
    return res


def main():
    d = sys.argv[1]
    out = {"name": os.path.basename(d.rstrip("/"))}
    ku = glob.glob(os.path.join(d, "r", "**", "kernel_util_routed.rpt"), recursive=True)
    if ku:
        out["kernel_util"] = kernel_util(open(ku[0]).read())
    ts = glob.glob(os.path.join(d, "r", "**", "hw_bb_locked_timing_summary_routed.rpt"), recursive=True) or \
        glob.glob(os.path.join(d, "r", "**", "*timing_summary_routed.rpt"), recursive=True)
    if ts:
        out["timing"] = timing(open(ts[0]).read())
        out["timing_report"] = os.path.relpath(ts[0], d)
    v = open(os.path.join(d, "verdict.txt")).read() if os.path.exists(os.path.join(d, "verdict.txt")) else ""
    out["did_not_meet_timing"] = "did not meet timing" in v
    m = re.search(r"^([0-9a-f]{64})\s+(\S+odin_fpga_hw\.xclbin)$", v, re.M)
    out["xclbin"] = {"sha256": m.group(1), "path": m.group(2)} if m else None
    d_t = (out.get("timing") or {}).get("design") or {}
    out["timing_met"] = (None if not d_t else (d_t["wns"] >= 0 and d_t["whs"] >= 0 and d_t["setup_failing"] == 0
                                                and d_t["hold_failing"] == 0))
    out["closed"] = (bool(m) and not out["did_not_meet_timing"]) or (out["timing_met"] is True and not out["did_not_meet_timing"])
    if not m and out["timing_met"] is None and not out["did_not_meet_timing"]:
        out["closed"] = None
    out["bitstream_written"] = bool(m)
    fu = glob.glob(os.path.join(d, "r", "**", "full_util_routed.rpt"), recursive=True)
    if fu:
        txt = open(fu[0]).read()
        tot = {}
        for key, pat in (("lut", r"^\| CLB LUTs\s+\|\s*(\d+)"), ("ff", r"^\| CLB Registers\s+\|\s*(\d+)"),
                         ("bram", r"^\| Block RAM Tile\s+\|\s*([\d.]+)")):
            mm = re.search(pat, txt, re.M)
            if mm:
                tot[key] = float(mm.group(1))
        out["device_used"] = tot


        plat = (out.get("kernel_util") or {}).get("platform") or {"lut": 122048, "ff": 165421, "bram": 198}
        out["units_total_from_device_minus_platform"] = {k: tot[k] - plat[k] for k in tot if k in plat}
    if out.get("kernel_util"):
        u = out["kernel_util"]["units"]
        out["units_total"] = {k: sum(r[k] for r in u.values()) for k in ("lut", "ff", "bram")}
        out["unit_count"] = len(u)
    json.dump(out, open(os.path.join(d, "parsed.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "kernel_util"}, indent=0)[:1500])


if __name__ == "__main__":
    main()
