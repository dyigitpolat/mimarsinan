""
import importlib.util, json, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); from test_images import sha
F = Path(sys.argv[1]); partial = "--partial" in sys.argv; D = json.loads((H / "PROGRAMS.json").read_text())["programs"]; S = (1, 2, 3, 4, 5)
sp = importlib.util.spec_from_file_location("pairs_stats", "records/06_build/headline_v46_pairs/pairs_stats.py"); PS = importlib.util.module_from_spec(sp); sp.loader.exec_module(PS)
code, dep, problems, split, seen = {}, {}, [], None, []


def load(p, gpu=False):
    ""
    n = p["id"].removeprefix("training.") + (".cuda" if gpu else "")
    if p["kind"] == "training code":
        r = json.loads((F / "training_code" / f"{n}.json").read_text()); a = {k: np.load(F / "training_code" / f"{n}.{k}.npy") for k in (("pred32", "labels") if gpu else ("pred32", "pred64", "labels"))}
        if any(sha(F / "training_code" / k) != v for k, v in r["files"].items()) or r["checkpoint_sha256"] != p["files"]["checkpoint"]["sha256"]: raise SystemExit(f"REFUSED: {p['id']}: a file is not at its recorded digest")
        return r["images"], a["labels"], a
    parts, at, y, out, im = sorted((F / "deployed" / p["id"]).glob("part_*.json")), 0, [], [], None
    for q in parts:
        r = json.loads(q.read_text()); im = r["images"]; o = q.parent / f"outputs_{q.stem[5:]}.npy"
        if r["lo"] != at or sha(o) != r["outputs_sha256"] or r["program_sha256"] != p["files"]["program"]["sha256"]: raise SystemExit(f"REFUSED: {p['id']}: part {q.name}")
        at = r["hi"]; out.append(np.load(o)); y.append(np.load(q.parent / f"labels_{q.stem[5:]}.npy"))
    o = np.concatenate(out); return {**im, "read": at}, np.concatenate(y), {"outputs": o, "pred": o.argmax(1)}


Y, res, gpu = None, {}, {}
for p in D:
    try: im, y, a = load(p)
    except (FileNotFoundError, ValueError):
        if partial: continue
        raise
    if Y is None: Y, split = y, im["split"]
    if not np.array_equal(y, Y) or im["split"] != split: raise SystemExit(f"REFUSED: {p['id']} read other images")
    seen.append(p["id"]); e = dict(network=p["network"], seed=p["seed"], kind=p["kind"], correct=int(((a["pred32"] if p["kind"] == "training code" else a["pred"]) == y).sum()))
    if p["kind"] == "training code": e["correct_float64"] = int((a["pred64"] == y).sum()); code[p["id"].removeprefix("training.")] = (a["pred32"], a["pred64"], e["correct"])
    else: dep[p["id"]] = (a["pred"], e["correct"])
    if p["kind"] == "training code" and "spec" not in p and (F / "training_code" / f"{p['id'].removeprefix('training.')}.cuda.json").is_file():
        _, yg, b = load(p, True); assert np.array_equal(yg, y); e["correct_gpu"] = int((b["pred32"] == y).sum()); gpu[p["id"].removeprefix("training.")] = e["correct_gpu"]
        if split == "development" and len(y) == 5000 and e["correct_gpu"] != p["development_count"]: problems.append(f"{p['id']}: {e['correct_gpu']} correct on the GPU, its training record states {p['development_count']}")
    if split == "development":
        if len(y) == 5000 and p["kind"] == "deployed" and e["correct"] != p["development_count"]: problems.append(f"{p['id']}: {e['correct']} correct, recorded {p['development_count']}")
        if p.get("development_outputs"):
            w = np.load(p["development_outputs"]["path"])[: len(y)]; e["outputs_differ_from_the_recorded_run"] = int((w != a["outputs"]).sum())
            if e["outputs_differ_from_the_recorded_run"]: problems.append(f"{p['id']}: {e['outputs_differ_from_the_recorded_run']} outputs differ from its recorded run")
    res[p["id"]] = e
n = len(Y); PRE = {"x1": ("C1s", "B6p"), "x07": ("C2s", "B6"), "half": ("C3s", "B6"), "fill": ("FNs", "B6")}
DECIDES = bool(gpu)
if split == "test" and not DECIDES: raise SystemExit("REFUSED: the deciding reading (GPU) is absent")
count = {"training code": lambda t, s: gpu[f"{t}_s{s}"] if DECIDES else code[f"{t}_s{s}"][2], "training code, without the teacher": lambda t, s: gpu[f"{t}_s{s}_noteacher"] if DECIDES else code[f"{t}_s{s}_noteacher"][2],
         "training code, CPU": lambda t, s: code[f"{t}_s{s}"][2], "training code, without the teacher, CPU": lambda t, s: code[f"{t}_s{s}_noteacher"][2], "deployed": lambda t, s: dep[f"{PRE[t][0]}{s}.T-INT.b.{PRE[t][1]}.256x64"][1]}


def gain(up, low, by):
    try: u, l = [count[by](up, s) for s in S], [count[by](low, s) for s in S]
    except KeyError:
        if partial: return None
        raise
    d = [i - j for i, j in zip(u, l)]; r = PS.paired(d, total=n); m, sd = float(np.mean(d)), float(np.std(d, ddof=1)); se = sd / math.sqrt(5); q1, q2 = 2.1318467863266499, 2.7764451051977987
    lower = m - q1 * se; assert abs(100 * lower / n - r["lower_pp"]) < 1e-6, (lower, r)
    return dict(counts={up: u, low: l}, accuracy_percent={up: 100 * float(np.mean(u)) / n, low: 100 * float(np.mean(l)) / n}, differences_images=d, mean_pp=100 * m / n, sd_pp=100 * sd / n, lower_95_one_sided_pp=100 * lower / n, interval_95_two_sided_pp=[100 * (m - q2 * se) / n, 100 * (m + q2 * se) / n], p_one_sided=r["p"])


prim = gain("x1", "fill", "training code"); o = dict(split=split, images=n, record=split == "test", networks_read=len(seen), problems=problems, training_code_reading="GPU, float32, the rule of the training record" if DECIDES else "CPU, float32 (a rehearsal without a GPU)")
o["primary"] = prim and dict(hypothesis="mean test accuracy of ResNet-18 x1 above that of the filling ResNet-10, paired by seed, one-sided t test, 4 degrees of freedom, level 0.05, training code", **prim, passes=prim["p_one_sided"] < 0.05)
o["descriptive"] = {"ResNet-18 x1/sqrt2 over the filling ResNet-10": gain("x07", "fill", "training code"), "the filling ResNet-10 over ResNet-18 x1/2": gain("fill", "half", "training code"), "ResNet-18 x1 over the filling ResNet-10, trained without the teacher": gain("x1", "fill", "training code, without the teacher"),
                    "ResNet-18 x1 over ResNet-18 x1/2 (runs of 28 December)": gain("x1", "half", "training code"), "ResNet-18 x1/sqrt2 over ResNet-18 x1/2 (runs of 28 December)": gain("x07", "half", "training code")}
o["the same on the CPU"] = {f"{a_} over {b_}{', without the teacher' if w else ''}": gain(a_, b_, "training code, without the teacher, CPU" if w else "training code, CPU") for a_, b_, w in (("x1", "fill", 0), ("x07", "fill", 0), ("fill", "half", 0), ("x1", "fill", 1))}
o["deployed"] = {f"{a_} over {b_}": gain(a_, b_, "deployed") for a_, b_ in (("x1", "fill"), ("x07", "fill"), ("fill", "half"), ("x1", "half"), ("x07", "half"))}
for i, (pred, c) in dep.items():
    t = {v[0]: k for k, v in PRE.items()}.get(i[:3]); k = {"S1": "densenet", "S4": "pyramid"}.get(i[:2]) or f"{t}_s{i[3]}"
    if k in code: res[i].update(training_code_correct=code[k][2], agree_float64=int((pred == code[k][1]).sum()), agree_float32=int((pred == code[k][0]).sum()), agree_percent=100 * float((pred == code[k][1]).mean()))
o["each"] = res; g = lambda x, k: x and round(x[k], 4)
o["slots"] = {"fill-gain": g(prim, "mean_pp"), "fill-low": g(prim, "lower_95_one_sided_pp"), "fill-p": g(prim, "p_one_sided"), "fill-gain-two": g(o["descriptive"]["ResNet-18 x1/sqrt2 over the filling ResNet-10"], "mean_pp"), "fill-low-two": g(o["descriptive"]["ResNet-18 x1/sqrt2 over the filling ResNet-10"], "lower_95_one_sided_pp"), "fill-over-half": g(o["descriptive"]["the filling ResNet-10 over ResNet-18 x1/2"], "mean_pp"),
              "b3-deployed": {"x07": g(o["deployed"]["x07 over fill"], "mean_pp"), "x1": g(o["deployed"]["x1 over fill"], "mean_pp")}, "b4-teacher": g(o["descriptive"]["ResNet-18 x1 over the filling ResNet-10, trained without the teacher"], "mean_pp"), **{n: {k: res.get(f"{i}.T-INT.b.B0.256x256", {}).get(k) for k in ("correct", "agree_float64", "agree_percent")} for n, i in (("m5-pyramid", "S4"), ("table3-densenet", "S1"))}}
(F / "ANALYSIS.json").write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({"split": split, "images": n, "networks": len(seen), "problems": problems[:12], "slots": o["slots"]}, indent=1)); sys.exit(1 if problems else 0)
