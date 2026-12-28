""
import argparse, json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent.parent / "equal_area_deployments/scripts"; sys.path[:0] = [str(Path(__file__).resolve().parent), str(H)]
from nets import *
import images
BUILD = Path("records/06_build"); TRAIN = FILL / "train"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--net", choices=list(NETS), required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", default="development")
    ap.add_argument("--out", required=True); ap.add_argument("--no-teacher", action="store_true"); ap.add_argument("--first", type=int, default=None); ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu"); a = ap.parse_args()
    inst = BUILD / "headline_v46_pairs" / f"s{a.seed}"; f, digest, dev, rec = checkpoint(a.net, a.seed, not a.no_teacher); arch_id = NETS[a.net][4]; job = f"Q-{arch_id}-b4444"
    x, y, facts = images.serve(a.split, a.first)
    if any(k.split(".")[0] == "mimarsinan" for k in sys.modules): raise SystemExit("REFUSED: another toolchain was imported first")
    sys.path.insert(0, str(inst))
    import screen_common as C, headline_models as M
    assert C.HERE == inst
    C.verify_lock(C.launcher_rules_sha256()); C.verify_snapshot(); tool = C.import_snapshot_toolchain(); rules = C.load_rules()
    sys.path.append(str(TRAIN)); import widths; widths.install(M)
    cand = json.loads((TRAIN / "candidates.json").read_text()); rules["architectures"] += cand["architectures"]; rules["jobs"] += cand["jobs"]
    import numpy as np, torch, train_headline as T
    from lane_quant import lane_quantize, lane_quantizers, set_lane_mode
    from stage_bits import assign_stage_bits, bits_by_stage
    from screen_data import CifarArrayDataset, make_loader, transforms_for
    torch.set_num_threads(1); spec = C.job_spec(rules, job); arch = C.arch_spec(rules, spec["arch"]); q = rules["quantization"]; r = json.loads(rec.read_text()); state = torch.load(f, map_location="cpu", weights_only=True)

    def network():
        torch.manual_seed(int(rules["recipe"]["seed"])); model, _, _ = T.build_checked(arch, rules); gm, census = lane_quantize(model, int(q["walk_weight_bits"]), int(q["output_bits"])); assign_stage_bits(gm, arch["units"], spec["bits"])
        assert {s: sorted(v) for s, v in bits_by_stage(gm, arch["units"]).items()} == {s + 1: [int(b)] for s, b in enumerate(spec["bits"])} and {k: census.get(k) for k in arch["lane_census"]} == arch["lane_census"]
        gm.load_state_dict(state, strict=True); set_lane_mode(gm, "quantize"); return gm.eval()

    gpu = a.device == "cuda"
    if gpu:
        if not torch.cuda.is_available(): raise SystemExit("REFUSED: no GPU is visible to this job")
        torch.cuda.set_per_process_memory_fraction(0.25, 0); T.set_determinism(int(rules["recipe"]["seed"]))

    def logits(model, dtype):
        ds = CifarArrayDataset(x, y, np.arange(len(y)), transforms_for("val")); out = []
        if gpu: model = model.to("cuda").to(memory_format=torch.channels_last)
        with torch.no_grad():
            for xb, _ in make_loader(ds, 500, shuffle=False, generator=None, workers=0, drop_last=False):
                xb = xb.to("cuda").contiguous(memory_format=torch.channels_last) if gpu else xb.to(dtype)
                out.append(model(xb).double().cpu())
        return torch.cat(out).numpy()
    t = time.time(); gm = network(); lanes = {n: float(m.act_theta.detach()) for n, m in lane_quantizers(gm)}; want = {l["quantizer"]: float(l["theta"]) for l in r["lanes"] if l.get("quantizer")}
    l32 = logits(gm, torch.float32); l64 = l32 if gpu else logits(network().double(), torch.float64); p32, p64 = l32.argmax(1), l64.argmax(1); top = np.sort(l32, 1)[:, -2:]
    name = f"{a.net}_s{a.seed}" + ("_noteacher" if a.no_teacher else "") + (".cuda" if gpu else ""); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); np.save(out / f"{name}.pred32.npy", p32); gpu or np.save(out / f"{name}.pred64.npy", p64); np.save(out / f"{name}.labels.npy", y)
    o = dict(net=a.net, seed=a.seed, teacher=not a.no_teacher, checkpoint=str(f), checkpoint_sha256=digest, images=facts, count=int((p32 == y).sum()), count_float64=None if gpu else int((p64 == y).sum()), predictions_float32_against_float64=None if gpu else int((p32 != p64).sum()),
             recorded_development_count=dev, lanes_equal_record=lanes == want, near_ties_below_1e_4=int(((top[:, 1] - top[:, 0]) < 1e-4).sum()), instance=str(inst), snapshot=str(Path(tool.__file__).resolve()), torch=torch.__version__, device=torch.cuda.get_device_name(0) if gpu else "cpu, one thread", s=round(time.time() - t, 1),
             files={p.name: sha(p) for p in sorted(out / f"{name}.{q}.npy" for q in ("pred32", "pred64", "labels")) if p.is_file()}, program_sha256=sha(__file__))
    (out / f"{name}.json").write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("net", "seed", "teacher", "count", "count_float64", "recorded_development_count", "lanes_equal_record", "s")}), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
