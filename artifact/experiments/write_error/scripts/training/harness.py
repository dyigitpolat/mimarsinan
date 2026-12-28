""
import hashlib, json, os, sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
BUILD = Path("records/06_build")
JOB, ARCH = "Q-R18-w100-b4444", "R18-w100"
SEED0 = BUILD / "screen_v42p/runs/C1"
SEED0_SHA = "e799b5c6aeb61763dd15026153baea5e8a4e35926813e488373d2ab1b3202089"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _refuse_test_batch(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        name = os.path.basename(p)
        if name in ("test", "test_batch") and "cifar" in p.lower() or (name.startswith("cifar") and ".tar" in name):
            raise RuntimeError(f"test split is locked: refused to open {p}")


sys.addaudithook(_refuse_test_batch)


def bind(seed: int):
    ""
    assert seed in (0, 1, 2) and "SCREEN_V42_DATA" not in os.environ
    inst = BUILD / "headline_v46" if seed == 0 else BUILD / "headline_v46_pairs" / f"s{seed}"
    sys.path.insert(0, str(inst))
    import train_headline as T
    import screen_common as C
    assert Path(T.__file__).parent == inst and C.HERE == inst
    rules_sha = (inst / "run_headline.sh").read_text().split("RULES_SHA256=", 1)[1].split()[0]
    digests = C.verify_lock(rules_sha)
    C.verify_snapshot()
    C.import_snapshot_toolchain()
    rules = T.load_rules()
    assert rules["recipe"]["seed"] == seed
    return T, C, rules, digests


def as_trained(seed: int):
    ""
    d = SEED0 if seed == 0 else BUILD / "headline_v46_pairs" / f"s{seed}" / "runs" / JOB
    r = json.loads((d / "result.json").read_text())
    assert r["status"] == "ok" and not r["smoke"]
    s = sha(d / "qat_final.pt")
    assert seed or s == SEED0_SHA
    return d / "qat_final.pt", s, int(r["qat_val_correct"])


def build(T, C, rules, state, device):
    ""
    import torch
    from lane_quant import lane_quantize, set_lane_mode
    from stage_bits import assign_stage_bits, bits_by_stage

    arch, q = C.arch_spec(rules, ARCH), rules["quantization"]
    torch.manual_seed(int(rules["recipe"]["seed"]))
    model, _, _ = T.build_checked(arch, rules)
    gm, census = lane_quantize(model, int(q["walk_weight_bits"]), int(q["output_bits"]))
    assign_stage_bits(gm, arch["units"], [4, 4, 4, 4])
    assert all(v == {4} for v in bits_by_stage(gm, arch["units"]).values())
    assert {k: census.get(k) for k in arch["lane_census"]} == arch["lane_census"] and census["rounding_as_declared"]
    gm.load_state_dict(state, strict=True)
    set_lane_mode(gm, "quantize")
    return gm.to(device).to(memory_format=torch.channels_last)
