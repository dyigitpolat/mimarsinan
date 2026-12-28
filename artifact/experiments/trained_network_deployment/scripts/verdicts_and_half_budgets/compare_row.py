""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
W = Path("records/revision/half_weights"); E2E = Path("records/e2e")
ap = argparse.ArgumentParser(); ap.add_argument("--row", required=True); ap.add_argument("--ref", default=None); a = ap.parse_args()
m, t, r, b, g = a.row.split("."); ref = Path(a.ref) if a.ref else None
if ref is None:
    own = W / "rows" / f"{m}.{t}.{r}.B0.{g}"
    ref = own if (own / "session.json").exists() and b != "B0" else (E2E / ("tlif_tuned" if r == "at" else "routeb") / "rows_r20" / f"{m}.{t}.{r}.B0.{g}")
def sha(x): x = np.ascontiguousarray(x); return hashlib.sha256(str(x.dtype).encode() + str(x.shape).encode() + x.tobytes()).hexdigest()
def outputs(d):
    if (d / "packed_fp64.npy").exists(): return np.load(d / "packed_fp64.npy")
    parts, at = [], 0
    for f in sorted((d / "parts").glob("packed_fp64_*.npy")):
        lo, hi = map(int, f.stem.split("_")[-2:])
        if lo != at: break
        parts.append(np.load(f)); at = hi
    return np.concatenate(parts)
x, y = outputs(W / "rows" / a.row), outputs(ref); n = min(len(x), len(y)); same = len(x) == len(y); x, y = x[:n], y[:n]
rec = {"row": a.row, "reference": str(ref), "images": n, "outputs": int(x.size), "outputs_differ": int((x != y).sum()), "max_abs_delta": float(np.abs(x - y).max()),
       "classes_differ": int((x.argmax(1) != y.argmax(1)).sum()), "digest": sha(x), "reference_digest": sha(y), "digest_equal": sha(x) == sha(y), "all_images": same and n == 5000}
(W / "rows" / a.row / ("compare.json" if n == 5000 else f"compare_first_{n}.json")).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
