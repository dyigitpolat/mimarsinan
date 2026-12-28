""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness as HN
seed, src = int(sys.argv[1]), sys.argv[2]; T, C, rules, _ = HN.bind(seed)
import torch
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'train')); import write_error as WE
torch.cuda.set_per_process_memory_fraction(0.08); dev = torch.device("cuda", 0); ck = HN.as_trained(seed)[0] if src == "as_trained" else src
gm = HN.build(T, C, rules, torch.load(ck, map_location="cpu", weights_only=True), dev).eval(); import screen_quant; screen_quant.FUSE_ON_CUDA = False
d = torch.load("records/revision/noise/probe/flat/dev.pt"); y = d["y"]; E = torch.load(sys.argv[3], weights_only=False); mods = dict(gm.named_modules()); order = [l.head.target for l in gm.lane_plan.lanes if l.lane_class == "L"]
W = {}; offset = WE.input_offsets(gm); print('crossbars that read an offset grid', [n for n in order if offset[n] is not None])
for n in order: wq, s = mods[n]._effective_quantized_weight(mods[n].weight); W[n] = (wq.detach().double(), None if s is None else s.detach().double())
gm = gm.double(); print("curve", E["curve"], "net", E["net"])
for k, dr in enumerate(E["draws"], 1):
    for i, n in enumerate(order):
        wq, s = W[n]; e = dr["errors"][i][: wq[0].numel()].T.reshape(wq.shape).to(dev) * (wq.abs().max() / 7); WE.exact_and_error(mods[n], (lambda weight, wq=wq, s=s: (wq, s)), (lambda wq, e=e: e), offset[n])
    with torch.no_grad(): o = torch.cat([gm(b.to(dev, torch.float64)) for b in d["x"].split(500)]).cpu()
    a = dr["outputs"]; c = lambda v: float((v.argmax(1) == y).double().mean()) * 100
    print(f"draw {k}: executor {c(a):.2f} %, training code with the same errors {c(o):.2f} %, equal predictions {float((o.argmax(1) == a.argmax(1)).double().mean())*100:.2f} %, correlation of outputs {float(torch.corrcoef(torch.stack([o.flatten(), a.flatten()]))[0,1]):.5f}", flush=True)
