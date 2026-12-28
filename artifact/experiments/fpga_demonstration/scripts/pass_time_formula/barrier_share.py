""
import csv
import json
import statistics as st
import sys


def main():
    census = {(r["sample"], r["core"]): r["census"] for r in json.load(open(sys.argv[1]))["pass_rows"]}
    rows = []
    for path in sys.argv[3:]:
        for r in csv.DictReader(open(path), delimiter="\t"):
            key = (int(r["sample"]), int(r["core"]))
            rows.append((key[1], int(r["device_cycles"]), census[key]["wait_cycles"]))
    out = {}
    for core in sorted({r[0] for r in rows}):
        m = [r for r in rows if r[0] == core]
        out[str(core)] = {"passes": len(m), "median_device_cycles": st.median(r[1] for r in m),
                          "barrier_cycles": m[0][2], "share_min": min(r[2] / r[1] for r in m),
                          "share_max": max(r[2] / r[1] for r in m)}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
