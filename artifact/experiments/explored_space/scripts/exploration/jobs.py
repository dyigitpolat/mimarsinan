""
import argparse, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--small", action="store_true"); ap.add_argument("--out", default=str(HERE / "jobs.json")); a = ap.parse_args()
T = json.loads((HERE / "timing.json").read_text())
CHIPS = ("neurram", "hermes_64", "isaac_like", "generic_estimated_22nm", "sram_cim_macro") + (() if a.small else ("study_compass", "study_isaac_like", "study_vr_like", "loihi", "truenorth", "odin"))
RANDOM = ("lenet5", "resnet18_w1q", "resnet20", "vit_leaf", "vit_lite_cct", "vgg16_bn", "resnet56", "resnet110", "resnet164_preact", "densenet_bc100", "tv_resnet18", "tv_resnet50", "vit_b16")
TRAINED = ("C1", "S1", "ViT"); GENERIC = "generic_estimated_22nm"

PRICES = {c: 3 * ((1 if c == "sram_cim_macro" or c.startswith("study_") else 2) + 1) for c in CHIPS}
LABELS = ("1", "2^-1/4", "2^-1/2", "2^-3/4", "1/2", "1/4", "1/8", "1/16", "chip", "w1/2")
jobs = []
def add(kind, name, argv, est, mem, needs=()): jobs.append(dict(id=name, kind=kind, argv=argv, est_s=round(est), mem_gb=mem, needs=list(needs)))
for net in RANDOM + TRAINED:
    t = T["networks"][net]
    for chip in (GENERIC,) if net in TRAINED else CHIPS:
        x = t["chips"].get(chip, 1.0) if chip != "odin" else 0.5
        pair = f"pair:{net}:{chip}"; add("pair", pair, ["run.py", "pair", net, chip], t["pair_s"] * x, t["mem_gb"])
        if chip == "odin" or (net, chip) in {("vit_lite_cct", c) for c in ("loihi", "truenorth")}: continue
        design_s = t["design_s"] * (1 - t["price_share"] * (1 - PRICES[chip] / 15))
        labels = list(LABELS) + (["row W1"] if net == "C1" else [])
        groups = [labels] if t["light"] else [[l] for l in labels]
        points = []
        for g in groups:
            name = f"point:{net}:{chip}:{'+'.join(g) if len(g) == 1 else 'all'}"; points.append(name)
            add("point", name, ["run.py", "point", net, chip, ",".join(g)], (t["network_s"] + len(g) * design_s) * x, t["mem_gb"], [pair])
        if net not in TRAINED: add("sample", f"sample:{net}:{chip}", ["sample.py", net, chip], t["build_s"] * x, t["build_gb"], points)
Path(a.out).write_text(json.dumps(jobs, indent=0))
by = {}
for j in jobs: b = by.setdefault(j["kind"], [0, 0.0]); b[0] += 1; b[1] += j["est_s"] / 3600
print({k: (n, round(h, 1)) for k, (n, h) in by.items()}, "CPU-h", round(sum(h for _n, h in by.values()), 1), "longest", max(jobs, key=lambda j: j["est_s"])["id"], round(max(j["est_s"] for j in jobs) / 60), "min")
