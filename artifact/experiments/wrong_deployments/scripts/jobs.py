""
import json, os
from pathlib import Path
D = Path(os.environ["D"]); NETS = ("resnet18q", "dense13", "res10", "dense7", "lenet5", "cnn4", "cnn8", "mlp4", "mlp8")
RULES = {"H0": (0, 0, 0, 0, 15, 10, 0, 12, 15), "H1-theta": (15, 15, 10, 8, 6, 6, 0, 0, 6), "H5-collapse": (12, 12, 6, 6, 6, 6, 0, 6, 0), "H8": (10, 12, 6, 6, 6, 6, 0, 0, 6), "R1": (15, 15, 10, 10, 0, 0, 0, 0, 0),
         "R2": (12, 12, 8, 8, 0, 0, 0, 0, 0), "R4": (10, 12, 6, 6, 6, 0, 4, 0, 6), "R6": (3, 15, 3, 20, 0, 0, 0, 0, 0)}
FAULTS = {k: {"resnet18q": 4, "dense13": 8, "res10": 6, "dense7": 6, "lenet5": 4, "cnn4": 5 + (k == "late")} for k in ("late", "rows", "theta")}
GPU = {"resnet18q": 11, "dense13": 9}; jobs = []
for seed in range(40):
    for rule, counts in RULES.items():
        for net, n in zip(NETS, counts):
            if seed < n: jobs.append((rule, net, seed, "row"))
    for kind, counts in FAULTS.items():
        for net, n in counts.items():
            if seed < n: jobs.append((kind, net, seed, "fault"))
out = []
for rule, net, seed, kind in jobs:
    stem = f"{'fault-' if kind == 'fault' else ''}{rule}_{net}_{seed:03d}"
    out.append({"name": stem, "class": "gpu" if net in GPU else "cpu", "mem": GPU.get(net, 6), "argv": [kind, rule, net, str(seed), "out/rows"], "row": f"out/rows/{stem}.json", "images": "", "images_control": 1000 if net == "resnet18q" else ""})
(D / "jobs.json").write_text(json.dumps(out, indent=0)); print(len(out), {c: sum(j["class"] == c for j in out) for c in ("gpu", "cpu")}, {n: sum(f"_{n}_" in j["name"] for j in out) for n in NETS})
