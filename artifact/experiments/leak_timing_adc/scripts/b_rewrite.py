""
from lib import *
import loader, configs, r18s
for member, width in (("C5", 0.25), ("C3", 0.5)):
    m = inventory.member(member); row = harvest._row(f"{member}.T-LIF.a.B0.256x256"); p = configs.checkpoint_of(row); net, *rest = loader.load_checkpoint(m, p)
    new = r18s.rewrite(net, width); x = torch.load("records/revision/throughput/n5/train512.pt", weights_only=False); xs, ys = x["x"].double(), x["y"]
    with torch.no_grad(): a, b = net.double().eval()(xs), new(xs)
    print(member, str(p), "max|d|", float((a - b).abs().max()), "of", float(a.abs().max()), "classes differ", int((a.argmax(1) != b.argmax(1)).sum()), "train512 correct", int((b.argmax(1) == ys).sum()), "params", sum(v.numel() for v in new.parameters()))
    torch.save(new.float().state_dict(), D / f"out/{member}_r18s.pt")
