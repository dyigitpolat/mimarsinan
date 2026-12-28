""
from lib import *
import b_net, b_params, math
RAB = "records/06_build/screen_v42p"; sys.path.insert(0, RAB)
from screen_data import load_split, load_train_batch
dev = "cuda" if torch.cuda.is_available() else "cpu"; name = sys.argv[2]; run = run_folder(D / "b_runs" / name / "map")
ir = entry(run, "Soft Core Mapping.ir_graph"); cfg = json.loads((D / "b_runs" / name / "map/config.json").read_text()); widths = tuple(max(8, int(c * cfg["deployment_parameters"]["model_config"]["width"] / 8 + .5) * 8) for c in (64, 128, 256, 512))
topo = b_net.topology(widths); P = b_params.params(ir, topo); ops = ir.get_compute_ops(); fused = entry(run, "Normalization Fusion.fused_model") if "Normalization Fusion.fused_model" in json.loads((run / "metadata.json").read_text()) else entry(run_folder(D / "b_runs" / name / "convert"), "Normalization Fusion.fused_model")
sd = torch.load(D / "out" / f"{name.split('_')[0]}_r18s.pt"); stem = [sd["stem_conv.weight"].to(dev), sd["stem_conv.bias"].to(dev)]; head = [sd["classifier.weight"].to(dev), sd["classifier.bias"].to(dev)]
per = {p.name: p for p in fused.get_perceptrons()}; s_in = float(torch.as_tensor(per["stem_conv_full"].activation_scale).max()); s_out = float(torch.as_tensor(per["stages_7_conv2_full"].activation_scale).max())
im, lb = load_train_batch(); tr, va = load_split(lb); assert not set(tr.tolist()) & set(va.tolist()); perm = np.random.default_rng(1).permutation(tr); held, fit = perm[-1000:], perm[:-1000]
M, S = (torch.tensor(v).view(1, 3, 1, 1).to(dev) for v in ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)))
X = torch.from_numpy(im).permute(0, 3, 1, 2); Y = torch.from_numpy(lb)
norm = lambda x: (x.to(dev).float() / 255 - M) / S
F = torch.nn.functional


def entry_train(x, T): return b_net.uniform(torch.floor((F.relu(F.conv2d(x, *stem, padding=1)) / s_in).clamp(0, 1).double() * T + 0.5), T)
def logits(counts, T): return F.linear(counts.mean((2, 3)) / T * s_out, *head)
def reading(P, T, k, idx, bs=100):
    ok = 0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = torch.from_numpy(idx[i:i + bs]); ok += int((logits(b_net.run(entry_train(norm(X[j]), T), topo, *P, k), T).argmax(1).cpu() == Y[j]).sum())
    return ok


def scaled(P, f): return [p[0].to(dev) for p in P], [p[1].to(dev) for p in P], [max(1.0, float(round(p[2] * f))) for p in P]


print("layers", [(t[0], tuple(p[0].shape), p[2], float(p[0].abs().max())) for t, p in zip(topo, P)], "scales", s_in, s_out, flush=True)
if sys.argv[1] == "search":
    res = []; idx = fit[:512]
    for T in (16, 32, 64):
        for k in (None, 3, 4, 5, 6):
            for f in ((1.0,) if k is None else (1.0, 0.9, 0.8, 0.7)):
                r = dict(T=T, leak_shift=k, threshold_factor=f, correct_of_512=reading(scaled(P, f), T, k, idx)); res.append(r); print(r, flush=True)
    write_json(sys.argv[3], dict(images="512 training images", network=name, results=res))
else:
    T, k, f, epochs, out = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), Path(sys.argv[7]); torch.manual_seed(0)
    W0, b0, th = scaled(P, f); W = [w.clone().requires_grad_() for w in W0]; b = [v.clone().requires_grad_() for v in b0]; bs = int(os.environ.get("BS", "100")); steps = int(epochs * len(fit) / bs)
    q = lambda w, m: w + (w.clamp(-m, m).round() - w).detach(); lim = [float(max(v.abs().max(), 1)) for v in b0]; opt = torch.optim.Adam([dict(params=W), dict(params=b)], lr=float(os.environ.get("LR", "0.1")), betas=(0.9, 0.99))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps)))); t0 = time.time(); g = np.random.default_rng(0); order = np.concatenate([g.permutation(fit) for _ in range(math.ceil(epochs) + 1)]); hist = []
    ints = lambda: [(w.detach().clamp(-127, 127).round(), v.detach().round(), t) for w, v, t in zip(W, b, th)]; view = lambda R: ([r[0] for r in R], [r[1] for r in R], [r[2] for r in R])
    print("before", reading(view(ints()), T, k, held), "of 1000 held-out training images; steps", steps, flush=True)
    for i in range(steps):
        j = torch.from_numpy(order[i * bs:(i + 1) * bs]); x = X[j].to(dev).float(); r = torch.randint(0, 9, (len(j), 2), device=dev); pad = F.pad(x, (4, 4, 4, 4)); gy = (r[:, :1] + torch.arange(32, device=dev))[:, :, None]; gx = (r[:, 1:] + torch.arange(32, device=dev))[:, None, :]
        x = pad[torch.arange(len(j), device=dev)[:, None, None], :, gy, gx].permute(0, 3, 1, 2); flip = torch.rand(len(j), device=dev) < 0.5; x[flip] = x[flip].flip(3); x = (x / 255 - M) / S
        c = b_net.run(entry_train(x, T), topo, [q(w, 127.0) for w in W], [v + (v.round() - v).detach() for v in b], th, k); loss = F.cross_entropy(logits(c, T), Y[j].to(dev), label_smoothing=0.1); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(W + b, 1e9); opt.step(); sch.step()
        if i % 50 == 49: hist.append((i + 1, round(float(loss), 3))); print(hist[-1], round(time.time() - t0, 1), flush=True)
        if i % 400 == 399: print("held-out training images", reading(view(ints()), T, k, held), flush=True)
    R = ints(); ok = reading(view(R), T, k, held); print("after", ok, "of 1000 held-out training images", round(time.time() - t0, 1), flush=True)
    torch.save(dict(params=[(w.cpu(), v.cpu(), t) for w, v, t in R], T=T, k=k, factor=f, epochs=epochs, held_correct=ok, topo=topo, name=name, seconds=round(time.time() - t0, 1), history=hist), out)
