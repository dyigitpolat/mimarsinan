""
import os; os.environ["OMP_NUM_THREADS"] = "4"
from silent import *
import dense, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "records/06_build/screen_v42p")
from screen_data import load_split, load_train_batch
out = D / "nets/dense13"; out.mkdir(parents=True, exist_ok=True); pt = out / "dense13.pt"
if not pt.exists():
    im, lb = load_train_batch(); tr, va = load_split(lb); assert len(tr) == 45000 and not set(tr.tolist()) & set(va.tolist()); torch.manual_seed(0); g = torch.Generator(device="cuda").manual_seed(0)
    M, S = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))); X = torch.from_numpy(im[tr]).permute(0, 3, 1, 2).cuda(); Y = torch.from_numpy(lb[tr]).long().cuda()
    net = dense.Dense(**dense.CIFAR)
    def with_bn(m):
        for n, c in list(m.named_children()):
            if isinstance(c, nn.Conv2d): setattr(m, n, nn.Sequential(nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False), nn.BatchNorm2d(c.out_channels)))
            else: with_bn(c)
        return m
    net = with_bn(net).cuda(); epochs, bs = 40, 256; steps = epochs * (45000 // bs); opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.2, total_steps=steps); t0 = time.time()
    for e in range(epochs):
        net.train(); perm = torch.randperm(45000, device="cuda", generator=g)
        for i in range(45000 // bs):
            j = perm[i * bs:(i + 1) * bs]; x = F.pad(X[j].float() / 255, (4, 4, 4, 4)); dy, dx = torch.randint(0, 9, (2, len(j)), device="cuda", generator=g); a = torch.arange(32, device="cuda"); x = x[torch.arange(len(j), device="cuda")[:, None, None], :, (dy[:, None] + a)[:, :, None], (dx[:, None] + a)[:, None, :]].permute(0, 3, 1, 2)
            f = torch.rand(len(j), device="cuda", generator=g) < 0.5; x = torch.where(f[:, None, None, None], x.flip(3), x); loss = F.cross_entropy(net((x - M) / S), Y[j], label_smoothing=0.1); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if e % 5 == 4: print("epoch", e + 1, "loss", round(float(loss), 3), round(time.time() - t0, 1), "s", flush=True)
    net = net.cpu().double().eval(); folded = dense.Dense(**dense.CIFAR).double().eval(); src = {n: m for n, m in net.named_modules()}
    with torch.no_grad():
        for n, m in folded.named_modules():
            if isinstance(m, nn.Conv2d): c, b = src[n][0], src[n][1]; k = b.weight / torch.sqrt(b.running_var + b.eps); m.weight.copy_(c.weight * k[:, None, None, None]); m.bias.copy_(b.bias - b.running_mean * k)
            elif isinstance(m, nn.Linear): m.load_state_dict(src[n].state_dict())
        z = torch.randn(4, 3, 32, 32).double(); print("folding changes the output by at most", float((folded(z) - net(z)).abs().max())); x = ((torch.from_numpy(im[va]).permute(0, 3, 1, 2).double() / 255) - M.cpu()) / S.cpu(); print("floating point, development images:", int((torch.cat([folded(q) for q in x.split(250)]).argmax(1).numpy() == lb[va]).sum()), "of", len(va), flush=True)
    torch.save(folded.float().state_dict(), pt)
cfg = json.loads((RA / "routeb/rows_r20/C5.T-LIF.a.B0.256x256/config.json").read_text()); dp, pcs = cfg["deployment_parameters"], cfg["platform_constraints"]
cfg.update(datasets_path=str(common.DATASETS_PATH), experiment_name="dense13", generated_files_path=str(out)); dp.update(model_type="silent_dense_cifar", model_config={}, weight_source=str(pt), deployment_metric_full_eval=False)
pcs.update(simulation_steps=32, target_tq=32, weight_bits=8, max_axons=1024, max_neurons=256, cores=[{"count": 200000, "has_bias": True, "max_axons": 1024, "max_neurons": 256}]); write_json(out / "config.json", cfg)
from mimarsinan.pipelining.session import PipelineSession
s = PipelineSession.from_config(json.loads(json.dumps(cfg)), sealed_paths=common.SEALED_PATHS); s.surface_config_advisories(); s.pipeline.run(stop_step="Normalization Fusion"); print("converted", flush=True)
