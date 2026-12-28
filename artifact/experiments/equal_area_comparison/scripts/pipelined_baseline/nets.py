""
import hashlib, importlib.util, json, sys
from pathlib import Path
R = Path("records/revision"); PB = R / "equal_area"; B3 = R / "equal_area_deployments"
_s = importlib.util.spec_from_file_location("b3_nets", B3 / "scripts/nets.py"); b3 = importlib.util.module_from_spec(_s); _s.loader.exec_module(b3)
sha = b3.sha

NETS = {
    "fill": ("ResNet-10 (128, 224, 256, 256)", "FN", "B6c", 242, 16, "fill", "R10-s128_224_256_256", (1, 2, 3, 4, 5)),
    "half": ("ResNet-18 x1/2", "C3", "B6c", 242, 16, "half", "R18-w050", (1,)),
    "big": ("ResNet-18 x1, 740 cores", "C1", "B6q", 740, 16, "x1", "R18-w100", (1,)),
    "big1": ("ResNet-18 x1, 740 cores, one input at a time", "C1", "B6o", 740, 1, "x1", "R18-w100", (1,)),
}
SHAPE = b3.SHAPE; BUFFER = 40960
row_key = lambda tag, seed: f"{NETS[tag][1]}s{seed}.T-INT.b.{NETS[tag][2]}.256x64"
KEYS = {row_key(t, s): (t, s) for t, n in NETS.items() for s in n[7]}


def document(tag, seed):
    ""
    key = row_key(tag, seed); m = next(r for r in json.loads((PB / "configs/MANIFEST.json").read_text())["rows"] if r["row"] == key); p = PB / f"configs/{key}.json"; d = sha(p)
    if d != m["config_sha256"]: raise SystemExit(f"REFUSED: {p} is at {d}, its manifest says {m['config_sha256']}")
    return json.loads(p.read_text()), p, d, m


def checkpoint(tag, seed): return b3.checkpoint(NETS[tag][5], seed)
def b3_row(tag, seed): return b3.row_key(NETS[tag][5], seed)
