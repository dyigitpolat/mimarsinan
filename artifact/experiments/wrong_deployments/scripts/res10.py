""
import torch, torch.nn as nn
from mimarsinan.pipelining.core.registry.model_registry import ModelRegistry


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__(); self.stride = stride
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1); self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(cout + cin, cout, 3, padding=1); self.relu_out = nn.ReLU()
        if stride != 1: self.pick = nn.Conv2d(cin, cin, 1, stride=stride); self.relu_pick = nn.ReLU()

    def forward(self, x):
        s = x if self.stride == 1 else self.relu_pick(self.pick(x))
        return self.relu_out(self.conv2(torch.cat([self.relu1(self.conv1(x)), s], dim=1)))


class Res10(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__(); w = (8, 16, 32); self.stem = nn.Conv2d(1, w[0], 3, stride=2, padding=1); self.stem_relu = nn.ReLU()
        self.stages = nn.Sequential(Block(w[0], w[1], 2), Block(w[1], w[1], 1), Block(w[1], w[2], 2), Block(w[2], w[2], 1)); self.pool = nn.AdaptiveAvgPool2d(1); self.flatten = nn.Flatten(); self.classifier = nn.Linear(w[2], num_classes)

    def forward(self, x): return self.classifier(self.flatten(self.pool(self.stages(self.stem_relu(self.stem(x))))))


@ModelRegistry.register("silent_res10", label="Small residual network (package silent)", category="torch")
class Res10Builder:
    def __init__(self, device, input_shape, num_classes, pipeline_config): self.num_classes = num_classes
    def build(self, configuration): return Res10(int(self.num_classes))
    @classmethod
    def get_config_schema(cls): return []
    @classmethod
    def validate_config(cls, config, platform_cfg, input_shape): return True
