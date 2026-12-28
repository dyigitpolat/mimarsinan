""
import os, sys, json, hashlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PAIRS = Path("records/06_build/headline_v46_pairs")
seed, job, frac, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
assert mode in ("noteacher", "control") and job.startswith("Q-") and "SCREEN_V42_DATA" not in os.environ


def refuse_test_batch(event, args):
    ""
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        name = os.path.basename(p)
        if name in ("test", "test_batch") and "cifar" in p.lower() or (name.startswith("cifar") and ".tar" in name):
            raise RuntimeError(f"test split is locked: refused to open {p}")


sys.addaudithook(refuse_test_batch)
sys.path.insert(0, str(PAIRS / f"s{seed}"))
import train_headline as T
import screen_common as C

out = HERE / ("runs" if mode == "noteacher" else "control") / f"s{seed}"
T.job_dir = lambda args: out / args.job
T.FLOAT_REEVAL_TOLERANCE_IMAGES = 0

if mode == "noteacher":
    _load_rules = T.load_rules

    def load_rules():
        rules = _load_rules()
        q = rules["recipe"]["qat_phase"]
        assert q["kd_ce_weight"] == 0.3
        q["kd_ce_weight"] = 1.0
        q["loss"] = "1.0 x cross-entropy + 0.0 x distillation (teacher weight 0)"
        return rules

    T.load_rules = load_rules

_write = T.write_result


def write_result(path, result, status, t_start):
    assert C.DATA_DIR == Path("/data/cifar100_train_only/cifar-100-python")
    result["b4"] = {"mode": mode, "seed": seed, "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "data_dir": str(C.DATA_DIR), "data_dir_files": sorted(os.listdir(C.DATA_DIR)),
                    "torch_num_threads": T.torch.get_num_threads()}
    _write(path, result, status, t_start)


T.write_result = write_result
rules_sha = (PAIRS / f"s{seed}" / "run_headline.sh").read_text().split("RULES_SHA256=", 1)[1].split()[0]
sys.exit(T.main(["--job", job, "--rules-sha256", rules_sha, "--mem-fraction", frac, "--workers", "6"]))
