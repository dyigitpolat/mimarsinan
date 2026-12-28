""
import os, sys, json, hashlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BUILD = Path("records/06_build")
seed, job, frac, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
smoke = int(sys.argv[5]) if len(sys.argv) > 5 else 0
assert mode in ("float", "teacher", "noteacher") and (mode == "float") == job.startswith("F-") and seed in range(6)
assert "SCREEN_V42_DATA" not in os.environ
INST = BUILD / "headline_v46" if seed == 0 else BUILD / "headline_v46_pairs" / f"s{seed}"


def refuse_test_batch(event, args):
    ""
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        name = os.path.basename(p)
        if name in ("test", "test_batch") and "cifar" in p.lower() or (name.startswith("cifar") and ".tar" in name):
            raise RuntimeError(f"test split is locked: refused to open {p}")


sys.addaudithook(refuse_test_batch)
sys.path.insert(0, str(INST))
import train_headline as T
import screen_common as C
import headline_models as H
assert Path(T.__file__).parent == INST and C.HERE == INST
sys.path.append(str(HERE))
import widths

widths.install(H)
CAND = json.loads((HERE / "candidates.json").read_text())
OUT = lambda m: HERE / "runs" / "teacher_pool" / f"s{seed}"
arch_id = job[2:].removesuffix("-b4444")
assert mode == "teacher" and seed and arch_id in ("R18-w050", "R18-w071", "R18-w100", "R10-w100")
T.job_dir = lambda args: (HERE / "smoke" / mode / f"s{seed}" if args.smoke_steps > 0 else OUT(mode)) / args.job
T.FLOAT_REEVAL_TOLERANCE_IMAGES = 0
_load_rules = T.load_rules


def load_rules():
    rules = _load_rules()
    have = {a["id"] for a in rules["architectures"]}
    assert not have & set(CAND["sets"]) and rules["recipe"]["seed"] == seed
    rules["architectures"] += CAND["architectures"]
    rules["jobs"] += CAND["jobs"]
    q = rules["recipe"]["qat_phase"]
    assert q["kd_ce_weight"] == 0.3
    if mode == "noteacher":
        q["kd_ce_weight"] = 1.0
        q["loss"] = "1.0 x cross-entropy + 0.0 x distillation (teacher weight 0)"
    return rules


T.load_rules = load_rules
_write = T.write_result
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_result(path, result, status, t_start):
    assert C.DATA_DIR == Path("/data/cifar100_train_only/cifar-100-python")
    result["fillnet"] = {"mode": mode, "seed": seed, "instance": str(INST), "entry_sha256": sha(__file__), "candidates_sha256": sha(HERE / "candidates.json"),
                         "widths_sha256": sha(HERE / "widths.py"), "data_dir": str(C.DATA_DIR), "data_dir_files": sorted(os.listdir(C.DATA_DIR)),
                         "torch_num_threads": T.torch.get_num_threads()}
    _write(path, result, status, t_start)


T.write_result = write_result
rules_sha = (INST / "run_headline.sh").read_text().split("RULES_SHA256=", 1)[1].split()[0]
sys.exit(T.main(["--job", job, "--rules-sha256", rules_sha, "--mem-fraction", frac, "--workers", "6"] + (["--smoke-steps", str(smoke)] if smoke else [])))
