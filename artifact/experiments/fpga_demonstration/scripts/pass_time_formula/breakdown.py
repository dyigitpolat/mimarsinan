""
import json
import os
import sys


def main():
    out = {}
    for path in sys.argv[2:]:
        r = json.load(open(path))
        rows, n = r["pass_rows"], len(r["samples"])
        part = {k: 1e3 * sum(x[k] for x in rows) / n for k in
                ("transcode_s", "bo_write_s", "sync_s", "run_s", "readback_s", "decode_s", "pass_total_s")}
        part["programming_ms"] = 1e3 * sum(c.get("core_program_s", 0.0) + (c.get("programming_run") or {}).get("run_s", 0.0)
                                           for c in r["core_rows"]) / n
        part["span_ms"] = 1e3 * r["time_per_inference_s"]
        part["passes"] = len(r["levels"])
        part["host_per_pass_ms"] = (part["transcode_s"] + part["bo_write_s"] + part["sync_s"] + part["readback_s"]
                                    + part["decode_s"]) / part["passes"]
        part["device_per_pass_ms"] = part["run_s"] / part["passes"]
        out[os.path.basename(os.path.dirname(path))] = part
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for k, v in out.items():
        print(k, {a: round(b, 2) for a, b in v.items()})


if __name__ == "__main__":
    main()
