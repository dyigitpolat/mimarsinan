""
import json, sys, hashlib, importlib.util
from pathlib import Path
F = Path(__file__).resolve().parents[1]; SHD = Path("records/refinement/barrier_elimination"); PAIRS = Path("records/06_build/headline_v46_pairs"); sys.path[:0] = [str(F / "scripts"), str(PAIRS)]
import shape as S, widths; from pairs_stats import paired, holm
_s = importlib.util.spec_from_file_location("bmodel", "records/refinement/barrier_time/scripts/model.py"); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
CH2 = [x for x in json.load(open(F / "train2/choice.json")) if x["set"] != "control"]; CH1 = [x for x in json.load(open(F / "train/choice.json")) if x["set"] != "control"]; LIM = {"45": 45.0, "58.4": 58.43, "100": 100.47}
WX = {"w025": "x1/4", "w035": "x1/(2 sqrt2)", "w050": "x1/2", "w071": "x1/sqrt2", "w100": "x1", "k097": "x97/128", "k044": "x44/128"}
name = lambda a: f"ResNet-{a[1:3]} " + (WX[a[4:]] if a[4:] in WX else "(" + ", ".join(a[5:].split("_")) + ")"); chan = lambda a: widths.channels(widths.width_of(a[4:]))
def res(folder, m, a, s):
    p = F / folder / f"runs/{m}/s{s}" / (f"F-{a}" if m == "float" else f"Q-{a}-b4444"); f = p / "result.json"
    if not f.exists(): return None, p
    r = json.loads(f.read_text())
    if r["status"] != "ok": return None, p
    assert not r["smoke"] and r["recipe"]["seed"] == s == r["fillnet"]["seed"] and r["val_total"] == 5000 and r["fillnet"]["data_dir_files"] == ["meta", "train"], f; return r, p
def count(folder, a, s, deep=False):
    f, fp = res(folder, "float", a, s); q, qp = res(folder, "teacher", a, s)
    if not q: return None
    ref = json.loads((PAIRS / f"s{s}/runs/Q-R18-w050-b4444/result.json").read_text()) if s else None
    assert f["total_updates"] == 7000 and q["total_updates"] == 3000 and q["float_val_correct_reeval"] == f["float_val_correct"] and q["fillnet"]["mode"] == "teacher" and q["workers"] == 6
    if ref: assert q["recipe"] == ref["recipe"] and q["digests"] == ref["digests"] and q["torch"] == ref["torch"] and q["teacher"]["sha256"] == ref["teacher"]["sha256"]
    if deep: assert q["float_checkpoint_sha256"] == hashlib.sha256((fp / "float_final.pt").read_bytes()).hexdigest()
    return q["qat_val_correct"]
A0 = {a: round(v * 50) for a, v in json.load(open(SHD / "out/accuracy.json")).items()}; A0.update({x["arch"]: count("train", x["arch"], 0) for x in CH1}); NEW2 = {x["arch"]: count("train2", x["arch"], 0) for x in CH2}; A0.update({a: v for a, v in NEW2.items() if v})
SD = json.load(open(F / "seeds.json")); C5 = {a: list(v) for a, v in SD["counts"].items()}; C5.update(SD["reference_counts"]["with_teacher_same_environment"])
for fo in ("train", "train2"):
    for a in {p.name[2:-6] for p in (F / fo / "runs/teacher").glob("s[1-5]/Q-*")}:
        v = [count(fo, a, s) for s in range(1, 6)] if a not in C5 and a != "R10-s128_224_256_256" else [None]
        if all(v): C5[a] = v
OCT = {a: [json.loads((PAIRS / f"s{x}/runs/Q-{a}-b4444/result.json").read_text())["qat_val_correct"] for x in range(1, 6)] for a in ("R18-w035", "R10-w050")}
P_, _, _ = M.load(str(SHD / "out/b40/price")); Q_, BAD, _ = M.load(str(F / "out/b40/price")); mine = {x["arch"] for x in CH1 + CH2}; PL = [p for p in P_ if p.N == 242 and p.arch in A0 and p.arch not in mine] + [p for p in Q_ if p.arch in mine]
SIDE = {"single": "none", "reload": "one"}
def plans(a, side, K=64): return [p for p in PL if p.arch == a and p.store == SIDE[side] and p.K == K]
def best(a, side, K=64, ax="time"): return min(plans(a, side, K), key=lambda p: (p.t0, p.e0) if ax == "time" else (p.e0, p.t0), default=None)
def members(side, K=64): return sorted({p.arch for p in PL if p.store == SIDE[side] and p.K == K and p.arch in A0})
def pick(side, lim, K=64): return min((a for a in members(side, K) if round(best(a, side, K).t0, 2) <= lim), key=lambda a: (-A0[a], best(a, side, K).t0), default=None)
pr = lambda x, y: {k: v for k, v in paired([i - j for i, j in zip(x, y)], total=5000).items() if k in ("d_images", "mean_pp", "sd_pp", "se_pp", "lower_pp", "p")}
if __name__ == "__main__":
    print(len(members("single")), "single,", len(members("reload")), "reload, unpriced:", [a for a in NEW2 if not plans(a, "reload")], "untrained:", [a for a, v in NEW2.items() if not v], "refused", len(BAD))
    for x in sorted(CH2, key=lambda x: x["time_us"]):
        a = x["arch"]; p = best(a, "reload"); print(f"{x['set']:8s} {a:24s} est {x['time_us']:.2f}", p and f"time {p.t0:.2f} energy {p.e0:.1f} B {p.B} loads {p.written}", "seed 0", NEW2[a], NEW2[a] and NEW2[a] / 50)
    out = {}
    for l, v in LIM.items():
        for s in SIDE:
            a = pick(s, v); near = [b for b in members(s) if round(best(b, s).t0, 2) <= v and A0[b] >= A0[a] - 25 and b != a]; out[f"{s}|{l}"] = dict(pick=a, count=A0[a], time_us=best(a, s).t0, energy_uJ=best(a, s).e0, has_five_seeds=a in C5, near=near, near_without_seeds=[b for b in near if b not in C5]); print(l, s, name(a), A0[a] / 50, round(best(a, s).t0, 2), "five seeds" if a in C5 else "no seeds", "near", [(b, A0[b], "5" if b in C5 else "-") for b in near])
    json.dump(out, open(F / "picks2.json", "w"), indent=1)
