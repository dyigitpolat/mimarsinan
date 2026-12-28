""
import json, os, subprocess, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sets import A; from pim_class import *
W = "records/revision/published_compilers"; ok = n = 0; out = {}
for m in A:
    for mode, blds in (("batch", ("release", "repair")), ("element", ("readme", "repair"))):
        for b in blds:
            r = next((p for l in LADDER for p in [f"{W}/runs/pim/{m}_s32__{mode}__{b}__{l}"] if (classify(p) or {}).get("class") == "compiled"), None)
            if not r: continue
            x = {}
            for l in subprocess.run([f"{W}/scripts/k6_second_count.sh", r + "/output/VerificationInfo.json"], capture_output=True, text=True).stdout.splitlines(): k, o, c = l.split(); x[(int(k), o)] = int(c)
            y = {(q["index"], o): c for q in json.load(open(r + "/count.json"))["nodes"] for o, c in q["instructions"].items()}
            if mode == "batch": tot = [sum(c for (k, o), c in z.items() if o == "VRELU") for z in (x, y)]; x, y = [{k: v for k, v in z.items() if k[1] != "VRELU"} for z in (x, y)]; same = x == y and tot[0] == tot[1]
            else: same = x == y
            n += 1; ok += same; out[os.path.basename(r)] = same
json.dump({"programs": n, "equal": ok, "runs": out}, open(W + "/runs/k6.json", "w"), indent=1); print("K6", ok, "of", n, "programs equal", [k for k, v in out.items() if not v])
