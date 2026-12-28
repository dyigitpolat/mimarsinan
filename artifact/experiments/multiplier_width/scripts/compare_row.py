""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
W = Path("records/revision/multiplier_width"); E = Path("records/e2e/records")
ap = argparse.ArgumentParser(); ap.add_argument("--row", required=True); a = ap.parse_args(); b0 = "S4.T-INT.b.B0.256x256"
def sha(x): x = np.ascontiguousarray(x); return hashlib.sha256(str(x.dtype).encode() + str(x.shape).encode() + x.tobytes()).hexdigest()
def outputs(d):
    if (d / "packed_fp64.npy").exists(): return np.load(d / "packed_fp64.npy")
    parts, at = [], 0
    for f in sorted((d / "parts").glob("packed_fp64_*.npy")):
        lo, hi = map(int, f.stem.split("_")[-2:])
        if lo != at: break
        parts.append(np.load(f)); at = hi
    return np.concatenate(parts) if parts else np.zeros((0, 100))
x = outputs(W / "rows" / a.row); y = np.load(E / "wi2/S4/e01_labels.npy"); L64, L32 = (np.load(E / f"wi2/S4/harness_logits_{k}.npy") for k in ("fp64", "fp32")); n = len(x); c = x.argmax(1); t64, t32 = L64[:n].argmax(1), L32[:n].argmax(1)
old = np.load(W.parent / "half_weights/rows" / b0 / "packed_fp64.npy")[:n]; d = np.abs(x - L64[:n])
TW = np.concatenate([np.load(q) for q in sorted((W.parent / "multiplier_width_24_bits/ref/all").glob("train_fp64w32_*.npy"))])[:n]; dw = np.abs(x - TW); tw = TW.argmax(1)
rec = {"row": a.row, "images": n, "correct": int((c == y[:n]).sum()), "training_fp64_correct": int((t64 == y[:n]).sum()), "training_fp32_correct": int((t32 == y[:n]).sum()), "class_as_training_fp64": int((c == t64).sum()), "class_as_training_fp32": int((c == t32).sum()),
       "outputs_against_training_fp64": {"max": float(d.max()), "median": float(np.median(d)), "images_with_all_outputs_within_1e-6": int((d.max(1) <= 1e-6).sum())},
       "against_training_with_its_own_weight_codes": {"class_equal": int((c == tw).sum()), "training_correct": int((tw == y[:n]).sum()), "max": float(dw.max()), "median": float(np.median(dw)), "images_with_all_outputs_within_1e-6": int((dw.max(1) <= 1e-6).sum())},
       "morning_B0_classes_equal": int((c == old.argmax(1)).sum()), "digest": sha(x)}
if a.row != b0:
    r = outputs(W / "rows" / b0); m = min(n, len(r)); rec["reference"] = {"row": str(W / "rows" / b0), "images": m, "outputs": int(m * 100), "outputs_differ": int((x[:m] != r[:m]).sum()), "max_abs_delta": float(np.abs(x[:m] - r[:m]).max()), "digest_equal": sha(x[:m]) == sha(r[:m]), "all_images": m == 5000}
(W / "rows" / a.row / ("compare.json" if n == 5000 else f"compare_first_{n}.json")).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
