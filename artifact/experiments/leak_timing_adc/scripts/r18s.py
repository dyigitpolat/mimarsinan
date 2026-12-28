""
import torch, torch.nn as nn
from mimarsinan.pipelining.core.registry.model_registry import ModelRegistry

R18_BASE = (64, 128, 256, 512)
snap8 = lambda v: max(8, int(v / 8 + 0.5) * 8)


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__(); self.stride = stride
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1); self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(cout + cin, cout, 3, padding=1); self.relu_out = nn.ReLU()
        if stride != 1: self.pick = nn.Conv2d(cin, cin, 1, stride=stride); self.relu_pick = nn.ReLU()

    def forward(self, x):
        s = x if self.stride == 1 else self.relu_pick(self.pick(x))
        return self.relu_out(self.conv2(torch.cat([self.relu1(self.conv1(x)), s], dim=1)))


class ResNet18S(nn.Module):
    def __init__(self, width, num_classes=100):
        super().__init__(); widths = tuple(snap8(c * width) for c in R18_BASE); self.widths = widths
        self.stem_conv = nn.Conv2d(3, widths[0], 3, padding=1); self.stem_relu = nn.ReLU(); units, cin = [], widths[0]
        for s, cout in enumerate(widths):
            for b in range(2): units.append(Block(cin, cout, 2 if (s > 0 and b == 0) else 1)); cin = cout
        self.stages = nn.Sequential(*units); self.head_pool = nn.AdaptiveAvgPool2d(1); self.flatten = nn.Flatten(); self.classifier = nn.Linear(cin, num_classes)

    def forward(self, x): return self.classifier(self.flatten(self.head_pool(self.stages(self.stem_relu(self.stem_conv(x))))))


def folded(conv, bn):
    g = bn.weight / torch.sqrt(bn.running_var + bn.eps); return conv.weight * g[:, None, None, None], bn.bias - bn.running_mean * g


@torch.no_grad()
def rewrite(net, width):
    out = ResNet18S(width, net.classifier.out_features).double().eval(); net = net.double().eval()
    w, b = folded(net.stem_conv, net.stem_bn); out.stem_conv.weight.copy_(w); out.stem_conv.bias.copy_(b)
    for old, new in zip(net.stages, out.stages):
        w, b = folded(old.conv1, old.bn1); new.conv1.weight.copy_(w); new.conv1.bias.copy_(b)
        w, b = folded(old.conv2, old.bn2); c = w.shape[0]; new.conv2.weight.zero_(); new.conv2.weight[:, :c].copy_(w); new.conv2.bias.copy_(b)
        if old.shortcut is None: new.conv2.weight[:, c:, 1, 1].copy_(torch.eye(c, dtype=w.dtype))
        else:
            new.pick.weight.copy_(torch.eye(new.pick.weight.shape[0], dtype=w.dtype)[:, :, None, None]); new.pick.bias.zero_(); k, kb = folded(old.shortcut[0], old.shortcut[1]); new.conv2.weight[:, c:, 1, 1].copy_(k[:, :, 0, 0]); new.conv2.bias.add_(kb)
    out.classifier.load_state_dict(net.classifier.state_dict()); return out


@ModelRegistry.register("lifadc_r18s", label="ResNet-18 with fused additions (package lifadc)", category="torch")
class R18SBuilder:
    def __init__(self, device, input_shape, num_classes, pipeline_config): self.device, self.input_shape, self.num_classes, self.pipeline_config = device, input_shape, num_classes, pipeline_config
    def build(self, configuration): return ResNet18S(float((configuration or {}).get("width", 1.0)), int(self.num_classes))
    @classmethod
    def get_config_schema(cls): return [{"key": "width", "type": "number", "label": "Width", "default": 1.0}]
    @classmethod
    def validate_config(cls, config, platform_cfg, input_shape): return float(config.get("width", 1.0)) > 0
