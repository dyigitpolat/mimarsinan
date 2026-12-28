""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
E2E = Path("records/e2e"); D = E2E / "driver"
sys.path.insert(0, str(D)); sys.path.insert(0, str(D / "harness_copy"))
import inventory, harness_reference as HR, copies
ap = argparse.ArgumentParser(); ap.add_argument("--member", required=True); ap.add_argument("--lo", type=int, default=0); ap.add_argument("--n", type=int, default=64); ap.add_argument("--dtype", default="fp64"); ap.add_argument("--weights32", action="store_true"); ap.add_argument("--trace", action="store_true"); ap.add_argument("--out", required=True); a = ap.parse_args()
torch.set_num_threads(1); t0 = time.time(); m = inventory.member(a.member); copies.verify()
sc, _ = HR.bind_copy(m.harness["harness"]); sc.verify_lock(sc.sha256_file(sc.RULES_MD)); sc.verify_snapshot(); sc.import_snapshot_toolchain(); rules = sc.load_rules()
from lane_quant import lane_quantizers, set_lane_mode
from screen_data import CifarArrayDataset, load_split, load_train_batch, transforms_for
ck = m.qat["qat"]; assert sc.sha256_file(ck.file) == ck.sha256
gm, census, ident = HR.build_screen(sc, m, rules); gm.load_state_dict(torch.load(ck.file, map_location="cpu", weights_only=True), strict=True); set_lane_mode(gm, "quantize"); gm.eval()
images, labels = load_train_batch(); _, val = load_split(labels); ds = CifarArrayDataset(images, labels, val, transforms_for("val")); x = torch.stack([ds[i][0] for i in range(a.lo, a.lo + a.n)])
if a.weights32:
    import screen_quant as SQ
    def quantized32(self, weight):
        bn = self._paired_bn[0] if self._paired_bn else None; w = weight.detach().float(); s = None
        if bn is not None:
            f = lambda c: (lambda s: torch.where(s >= 0, s.clamp_min(SQ.FOLD_SCALE_FLOOR), s.clamp_max(-SQ.FOLD_SCALE_FLOOR)))(bn.weight.detach().to(c) / torch.sqrt(bn.running_var.to(c) + bn.eps))
            w, s = w * f(torch.float32).reshape((-1,) + (1,) * (w.dim() - 1)), f(torch.float64)
        scale = (2 ** (self.w_bits - 1) - 1) / w.abs().max().clamp_min(1e-12); return torch.round(w * scale).double() / scale.double(), s
    for c in (SQ.QConv2d, SQ.QLinear): c._effective_quantized_weight = quantized32
dt = torch.float64 if a.dtype == "fp64" else torch.float32; gm = gm.to(dt); trace = {}
if a.trace:
    for name, q in lane_quantizers(gm): q.register_forward_hook(lambda mod, i, o, name=name.split(".")[-1]: trace.setdefault(name, []).append((i[0].numpy().copy(), o.numpy().copy())))
with torch.no_grad(): out = torch.cat([gm(x[i:i + 8].to(dt)).double() for i in range(0, a.n, 8)]).numpy()
d = Path(a.out); d.mkdir(parents=True, exist_ok=True); np.save(d / f"train_{a.dtype}{'w32' if a.weights32 else ''}_{a.lo:05d}_{a.lo + a.n:05d}.npy", out)
if a.trace: np.savez(d / f"train_trace{'_w32' if a.weights32 else ''}.npz", **{f"{k}|in": np.concatenate([p[0] for p in v]) for k, v in trace.items()}, **{f"{k}|out": np.concatenate([p[1] for p in v]) for k, v in trace.items()})
rec = np.load(E2E / f"records/wi2/{a.member}/harness_logits_{a.dtype}.npy")[a.lo: a.lo + a.n]; dl = np.abs(out - rec)
print(json.dumps({"images": a.n, "dtype": a.dtype, "weight_codes_in_float32": a.weights32, "against_the_recorded_training_outputs": {"max": float(dl.max()), "median": float(np.median(dl)), "classes_equal": int((out.argmax(1) == rec.argmax(1)).sum())}, "grids_traced": len(trace), "wall_s": round(time.time() - t0)}))
