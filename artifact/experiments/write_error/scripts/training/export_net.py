""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness as HN
seed, src, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
T, C, rules, digests = HN.bind(seed)
import torch
T.set_determinism(seed); torch.cuda.set_per_process_memory_fraction(0.06)
dev = torch.device("cuda", 0)
ckpt, digest, recorded = HN.as_trained(seed) if src == "as_trained" else (Path(src), HN.sha(src), None)
state = torch.load(ckpt, map_location="cpu", weights_only=True)
gm = HN.build(T, C, rules, state, dev).eval()
from screen_quant import QConv2d, QLinear
mods = dict(gm.named_modules()); plan = gm.lane_plan
names = {n.name: n for n in gm.graph.nodes}
def grid_of(node):
    ""
    while node.op == "call_module" and not node.target.startswith("lane_quant."): node = node.args[0]
    assert node.op == "call_module", node
    return node.target.split(".", 1)[1]
layers, taps = [], {}
for lane in plan.lanes:
    if lane.lane_class != "L": continue
    m = mods[lane.head.target]; bn = m._paired_bn[0] if m._paired_bn else None
    with torch.no_grad():
        if bn is None: s = torch.ones(m.weight.shape[0], device=dev); mean = torch.zeros_like(s); beta = m.bias
        else:
            assert m.bias is None
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps); assert bool((s.abs() > 1e-5).all()); mean, beta = bn.running_mean, bn.bias
        w = m.weight * s.reshape((-1,) + (1,) * (m.weight.dim() - 1)); q = 2 ** (m.w_bits - 1) - 1
        scale = q / w.abs().max(); codes = torch.round(w * scale); wq, _ = m._effective_quantized_weight(m.weight)
        assert torch.equal(codes / scale, wq)
    add = [n for n, k in zip(lane.nodes, lane.kinds) if k == "add"]
    operand = None
    if add:
        others = [a for a in add[0].args if a.op == "call_module" and a.target.startswith("lane_quant.")]; assert len(others) == 1; operand = grid_of(others[0])
    layers.append(dict(name=lane.head.target, codes=codes.to(torch.int8).cpu(), scale=float(scale), scale_dtype=str(scale.dtype), s=s.double().cpu(),
                       mean=mean.double().cpu(), beta=beta.detach().double().cpu(), input=grid_of(lane.head.args[0]), operand=operand,
                       output=None if lane.logits else lane.quantizer.split(".", 1)[1]))
from lane_quant import lane_quantizers
lanes = {n.split(".", 1)[1]: dict(theta=float(q.act_theta), shift=float(q.act_shift) if q.signed else 0.0, signed=bool(q.signed), rounding=q.rounding, bits=q.bits) for n, q in lane_quantizers(gm)}
d = torch.load("records/revision/noise/probe/flat/dev.pt"); x, y = d["x"], d["y"]
with torch.no_grad(): fp32 = torch.cat([gm(b.to(dev).contiguous(memory_format=torch.channels_last)) for b in x.split(500)]).cpu()
correct = int((fp32.argmax(1) == y).sum())

gd = gm.double(); taps64 = {}
for l in layers:
    m = mods[l["name"]]; wq = (l["codes"].double() / l["scale"]).to(dev); s = l["s"].to(dev); m._effective_quantized_weight = (lambda weight, wq=wq, s=s, bn=bool(m._paired_bn): (wq, s if bn else None))
import screen_quant; screen_quant.FUSE_ON_CUDA = False
with torch.no_grad(): fp64 = torch.cat([gd(b.to(dev, torch.float64)) for b in x.split(500)]).cpu()
rec = dict(seed=seed, checkpoint=str(ckpt), sha256=digest, recorded=recorded, correct_fp32=correct, correct_fp64=int((fp64.argmax(1) == y).sum()),
           fp32_fp64_predictions_differ=int((fp32.argmax(1) != fp64.argmax(1)).sum()))
if recorded is not None: assert correct == recorded, (correct, recorded)
torch.save(dict(record=rec, layers=layers, lanes=lanes, fp32=fp32, fp64=fp64), out); print(rec, flush=True)
