""
import json, sys, hashlib
from pathlib import Path
F = Path(__file__).resolve().parents[1]; PAIRS = Path("records/06_build/headline_v46_pairs"); sys.path.insert(0, str(PAIRS)); from pairs_stats import paired
G = json.load(open("records/revision/filling_networks/train/gains_R10-s128_224_256_256.json"))["counts"]; NEW = sys.argv[1].split(","); cnt = {}; runs = []
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); strip = lambda q: {k: v for k, v in q.items()}
for a in NEW:
    for s in range(1, 6):
        fd, qd = F / f"train/runs/float/s{s}/F-{a}", F / f"train/runs/teacher/s{s}/Q-{a}-b4444"; f, q = (json.loads((d / "result.json").read_text()) for d in (fd, qd)); ref = json.loads((PAIRS / f"s{s}/runs/Q-R18-w050-b4444/result.json").read_text()); fs = sha(fd / "float_final.pt")
        assert f["status"] == q["status"] == "ok" and f["total_updates"] == 7000 and q["total_updates"] == 3000 and q["val_total"] == 5000 and q["recipe"] == ref["recipe"] and q["digests"] == ref["digests"] and q["torch"] == ref["torch"] and q["workers"] == ref["workers"] == 6 and q["teacher"]["sha256"] == ref["teacher"]["sha256"]
        assert q["float_checkpoint_sha256"] == fs and q["float_val_correct_reeval"] == f["float_val_correct"] and q["fillnet"]["mode"] == "teacher" and q["fillnet"]["data_dir_files"] == ["meta", "train"]
        cnt.setdefault(a, []).append(q["qat_val_correct"]); runs.append(dict(net=a, seed=s, float_dev=f["float_val_correct"], dev=q["qat_val_correct"], checkpoint=str(qd / "qat_final.pt"), sha256=sha(qd / "qat_final.pt")))
out = dict(split="development, 5,000 images", counts=cnt, reference_counts={k: G[k] for k in ("with_teacher_same_environment", "with_teacher")}, runs=runs, mean_accuracy={a: round(sum(v) / 250, 3) for a, v in cnt.items()}, pairs={})
P = lambda x, y: {k: v for k, v in paired([i - j for i, j in zip(x, y)], total=5000).items() if k in ("d_images", "mean_pp", "sd_pp", "se_pp", "lower_pp", "p")}
ref = {"main (runs of 28 December)": G["with_teacher_same_environment"], "records of October": G["with_teacher"]}
for w, R in ref.items():
    for a in NEW + ["R10-s128_224_256_256"]:
        for m in ("R18-w071", "R18-w100"): out["pairs"][f"{m} minus {a} | {w}"] = P(R[m], cnt.get(a) or R[a])
    for a in NEW:
        for b in ("R10-s128_224_256_256", "R18-w050"): out["pairs"][f"{a} minus {b} | {w}"] = P(cnt[a], R[b])
if len(NEW) == 2: out["pairs"][f"{NEW[1]} minus {NEW[0]}"] = P(cnt[NEW[1]], cnt[NEW[0]])
json.dump(out, open(F / "seeds.json", "w"), indent=1); print(cnt, out["mean_accuracy"], {m: sum(v) / 250 for m, v in G["with_teacher_same_environment"].items()})
for k, v in out["pairs"].items(): print(f"{k}: {v['d_images']} mean {v['mean_pp']:+.2f} SD {v['sd_pp']:.2f} lower {v['lower_pp']:+.2f} p {v['p']:.3g}")
