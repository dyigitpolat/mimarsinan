""
import hashlib, json
from pathlib import Path
R = Path("records/revision"); FILL, BUD = R / "filling_networks", R / "replication_pricing"
B3 = R / "equal_area_deployments"
SEEDS = (1, 2, 3, 4, 5)

NETS = {
    "fill": ("ResNet-10 (128, 224, 256, 256)", "FN", "B6", FILL / "price", "R10-s128_224_256_256", "teacher", "fill"),
    "half": ("ResNet-18 x1/2", "C3", "B6", BUD, "R18-w050", "teacher_pool", "half"),
    "x07": ("ResNet-18 x1/sqrt2", "C2", "B6", BUD, "R18-w071", "teacher_pool", "x07"),
    "x1": ("ResNet-18 x1", "C1", "B6p", BUD, "R18-w100", "teacher_pool", "x1_partition"),
}
SHAPE = {"fill": {"depth": "R10", "channels": [128, 224, 256, 256]}, "half": {"depth": "R18", "width": 0.5}, "x07": {"depth": "R18", "width": 2 ** -0.5}, "x1": {"depth": "R18", "width": 1.0}}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def row_key(tag, seed):
    return f"{NETS[tag][1]}s{seed}.T-INT.b.{NETS[tag][2]}.256x64"


KEYS = {row_key(t, s): (t, s) for s in SEEDS for t in NETS}


def document(tag, seed):
    ""
    folder = NETS[tag][3] / "configs"; key = row_key(tag, seed)
    m = next(r for r in json.loads((folder / "MANIFEST.json").read_text())["rows"] if r["row"] == key); p = folder / f"{key}.json"
    d = sha(p)
    if d != m["config_sha256"]:
        raise SystemExit(f"REFUSED: {p} is at {d}, its manifest says {m['config_sha256']}")
    return json.loads(p.read_text()), p, d, m


def checkpoint(tag, seed, teacher=True):
    ""
    arch = NETS[tag][4]; g = json.loads((FILL / "train/gains_R10-s128_224_256_256.json").read_text())
    if tag == "fill":
        q = next(r for r in g["runs"] if r["seed"] == seed)["with_teacher" if teacher else "without_teacher"]; f, want, dev = q["checkpoint"], q["sha256"], q["dev"]
    elif teacher:
        q = next(r for r in g["pool_runs"] if r["seed"] == seed and r["net"] == arch); f, want, dev = q["checkpoint"], q["sha256"], q["rerun"]
    else:
        q = next(r for r in json.loads((R / "training_without_teacher/results.json").read_text())["runs"] if r["seed"] == seed and r["net"] == arch); f, want, dev = q["checkpoint"], q["checkpoint_sha256"], q["dev_correct"]
    f = Path(f); r = json.loads((f.parent / "result.json").read_text())
    if sha(f) != want or int(r["qat_val_correct"]) != int(dev) or not r["finished_at"].startswith(("2026-12-27", "2026-12-28")):
        raise SystemExit(f"REFUSED: {f} is not the recorded network ({want}, {dev} correct, 27 or 28 December)")
    return f, want, int(dev), f.parent / "result.json"
