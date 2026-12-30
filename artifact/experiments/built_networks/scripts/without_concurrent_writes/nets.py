""
import hashlib, importlib.util, json
from pathlib import Path
R = Path("records/revision"); SH = Path("records/refinement/barrier_elimination"); DP = SH / "deploy"; PB = R / "equal_area"; B3 = R / "equal_area_deployments"
_s = importlib.util.spec_from_file_location("b3_nets", B3 / "scripts/nets.py"); b3 = importlib.util.module_from_spec(_s); _s.loader.exec_module(b3); sha = b3.sha
PLANS = json.loads((DP / "plans.json").read_text()) if (DP / "plans.json").exists() else {}

NETS = {
    "fill": ("ResNet-10 (128, 224, 256, 256)", "FN", "B8", 242, "fill", "R10-s128_224_256_256", R / "filling_networks/price/configs", "B6"),
    "fillone": ("ResNet-10 (128, 224, 256, 256), one input at a time", "FN", "B8o", 242, "fill", "R10-s128_224_256_256", R / "filling_networks/price/configs", "B6"),
    "x07": ("ResNet-18 x1/sqrt2", "C2", "B8", 242, "x07", "R18-w071", R / "replication_pricing/configs", "B6"),
    "x07b16": ("ResNet-18 x1/sqrt2, batch 16", "C2", "B8s", 242, "x07", "R18-w071", R / "replication_pricing/configs", "B6"),
    "x1": ("ResNet-18 x1", "C1", "B8", 242, "x1", "R18-w100", R / "replication_pricing/configs", "B6"),
    "x1b16": ("ResNet-18 x1, batch 16", "C1", "B8s", 242, "x1", "R18-w100", R / "replication_pricing/configs", "B6"),
    "x1port": ("ResNet-18 x1, fewer cores", "C1", "B8p", None, "x1", "R18-w100", R / "replication_pricing/configs", "B6"),
    "half": ("ResNet-18 x1/2", "C3", "B8", 242, "half", "R18-w050", R / "replication_pricing/configs", "B6"),
}
SEEDS = (1, 2, 3, 4, 5); BUFFER = 40960
row_key = lambda tag, seed: f"{NETS[tag][1]}s{seed}.T-INT.b.{NETS[tag][2]}.256x64"
KEYS = {row_key(t, s): (t, s) for t in NETS for s in SEEDS}


def document(tag, seed):
    ""
    key = row_key(tag, seed); m = next(r for r in json.loads((DP / "configs/MANIFEST.json").read_text())["rows"] if r["row"] == key); p = DP / f"configs/{key}.json"; d = sha(p)
    if d != m["config_sha256"]: raise SystemExit(f"REFUSED: {p} is at {d}, its manifest says {m['config_sha256']}")
    return json.loads(p.read_text()), p, d, m


def checkpoint(tag, seed): return b3.checkpoint(NETS[tag][4], seed)
def b3_row(tag, seed): return b3.row_key(NETS[tag][4], seed)
