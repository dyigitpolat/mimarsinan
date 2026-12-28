""
import json; from pathlib import Path
import torch, torch.nn.functional as F
TABLE = Path(__file__).with_name("error_table.json")


def crossbars(gm):
    from screen_quant import QConv2d, QLinear
    return [(n, m) for n, m in gm.named_modules() if isinstance(m, (QConv2d, QLinear))]


def input_offsets(gm) -> dict:
    ""
    mods, out = dict(gm.named_modules()), {}
    for node in gm.graph.nodes:
        if node.op != "call_module" or node.target not in dict(crossbars(gm)): continue
        source = node.args[0]
        while not (source.op == "call_module" and source.target.startswith("lane_quant.")): source = source.args[0]
        q = mods[source.target]; out[node.target] = q if q.signed else None
    return out


def exact_and_error(m, exact, error, offset):
    ""
    def rest():
        step = offset.act_theta / offset.levels; return offset.act_shift - torch.round(offset.act_shift.detach() / step.detach()) * step
    held = {}
    def weights(weight):
        wq, s = exact(weight); e = error(wq)
        if e is None: return wq, s
        held["e"] = e.to(wq.dtype); held["o"] = None if offset is None else rest()
        return wq + held["e"], s
    m._effective_quantized_weight = weights
    if offset is None: return
    assert isinstance(m, torch.nn.Conv2d) and m.padding_mode == "zeros" and m.bias is None
    def conv(x, w, bias):
        y = F.conv2d(x, w, bias, m.stride, m.padding, m.dilation, m.groups)
        if held.get("e") is None: return y
        return y + F.conv2d(held["o"].to(x.dtype).expand_as(x), held.pop("e"), None, m.stride, m.padding, m.dilation, m.groups)
    m._conv_forward = conv


def install(gm, curve: str, share: float, seed: int, device) -> int:
    ""
    if share == 0: return 0
    t = json.loads(TABLE.read_text()); std = torch.tensor(t["curves"][curve]["std_in_code_units"], dtype=torch.float32, device=device) * share; grid = 2.0 ** t["fraction_bits"]
    gen = torch.Generator(device); gen.manual_seed(seed); n = 0; offsets = input_offsets(gm)
    assert [k for k, v in offsets.items() if v is not None] == ["stem_conv"]
    for name, m in crossbars(gm):
        top = 2 ** (m.w_bits - 1) - 1; assert top == 7
        def error(wq, m=m, top=top):
            if not m.training: return None
            with torch.no_grad():
                full = wq.abs().max(); codes = torch.round(wq / full * top)
                return torch.round(torch.randn(wq.shape, generator=gen, device=wq.device) * std[(codes + top).long()] * grid) / grid * (full / top)
        exact_and_error(m, m._effective_quantized_weight, error, offsets[name]); n += 1
    return n


class Loads(torch.nn.Module):
    ""

    def __init__(self, gm, loads: int):
        super().__init__(); self.net, self.loads = gm, int(loads)

    def forward(self, x):
        if not self.training or self.loads == 1: return self.net(x)
        assert len(x) % self.loads == 0
        return torch.cat([self.net(part) for part in x.chunk(self.loads)])


def freeze_statistics(gm) -> int:
    ""
    n = 0
    for m in gm.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.train = lambda mode=True, m=m: torch.nn.Module.train(m, False); m.eval(); n += 1
    return n
