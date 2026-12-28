""
import sys
from pathlib import Path
DRIVER = Path("records/e2e/driver")


def serve(split, first=None):
    if split == "development":
        return development(first)
    if split == "test":
        sys.path.insert(0, "records/revision/third_evaluation"); import test_images
        x, y, facts = test_images.load()
        return (x, y, facts) if first is None else (x[:first], y[:first], {**facts, "first": first})
    raise SystemExit(f"REFUSED: no split {split!r}")


def development(first=None):
    ""
    import hashlib, json, pickle
    import numpy as np
    md5 = "16019d7e3df5f24257cddd939b257f8d"; path = Path("/data/cifar100_train_only/cifar-100-python/train"); raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != md5: raise SystemExit(f"REFUSED: {path} is not the training batch")
    e = pickle.loads(raw, encoding="latin1"); x = np.asarray(e["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1); y = np.asarray(e["fine_labels"], dtype=np.int64)
    f = DRIVER.parents[2] / "06_build/screen_v42/val_split_e01.json"; b = f.read_bytes()
    if hashlib.sha256(b).hexdigest() != "f923919b8d1656f8f47ffce428b907c9366fab08316d71c4486a4f01f27809f2": raise SystemExit("REFUSED: the split file changed")
    v = np.asarray(json.loads(b)["val_indices"], dtype=np.int64)
    if hashlib.sha256(",".join(str(int(i)) for i in v).encode()).hexdigest() != "bdc486b322b90bdb76e347544a09d3cc047cfbe75b8172466f02dd2244157337": raise SystemExit("REFUSED: the split indices changed")
    v = v if first is None else v[:first]
    return x[v].copy(), y[v].copy(), {"split": "development", "images": len(v), "source": str(path), "md5": md5}
