""
import json, os, sys, numpy as np
from pathlib import Path
D = Path(os.environ["D"]); res = {(r["rule"], r["network"], r["seed"]): r for r in json.loads((D / "results.json").read_text())["rows"]}; y = {}; bad = n = 0; passes = {t: 0 for t in (0, 0.1, 0.25, 0.5, 1.0)}; wrong = 0
for f in sorted((D / "out/rows/pred").glob("*.npz")):
    j = json.loads((D / "out/rows" / f"{f.stem}.json").read_text()); r = res[(j["rule"], j["network"], j["seed"])]
    if "correct" not in r: continue
    relays = j["draw"]["relays"]; tag = f"{j['network']}_{j['draw']['semantics']}{'' if relays else '_norelay'}{'_dither' if j['draw']['dither'] else ''}"
    if tag not in y: z = np.load(D / "refs" / f"{tag}.npz"); y[tag] = (z["labels"], z["outputs"].argmax(1))
    lab, ref = y[tag]; p = np.load(f); a = p["off"]; k = len(a); got = (int((a == lab[:k]).sum()), int((ref[:k] == lab[:k]).sum()), int((a != ref[:k]).sum())); n += 1
    if got != (r["correct"], r["correct_reference"], r["classes_differ"]): bad += 1; print("differs", f.stem, got)
    if "on" in p and not (p["on"] == ref[:len(p["on"])]).all(): bad += 1; print("control differs", f.stem)
    if j["kind"] == "rule" and r["outcome"] == "wrong outputs":
        wrong += 1
        for t in passes: passes[t] += got[0] >= got[1] - t / 100 * k - 1e-9
print("rows counted again", n, "disagreements", bad, "| wrong (rules)", wrong, "passing", passes)
