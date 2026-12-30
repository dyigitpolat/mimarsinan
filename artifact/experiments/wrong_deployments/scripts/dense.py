""
import torch, torch.nn as nn
from mimarsinan.pipelining.core.registry.model_registry import ModelRegistry


class DenseBlock(nn.Module):
    def __init__(self, cin, growth, layers, cout=None):
        super().__init__(); self.convs = nn.ModuleList(); self.relus = nn.ModuleList(); c = cin
        for _ in range(layers): self.convs.append(nn.Conv2d(c, growth, 3, padding=1)); self.relus.append(nn.ReLU()); c += growth
        self.out = nn.Conv2d(c, cout, 3, stride=2, padding=1) if cout else nn.Conv2d(c, c // 2, 1); self.relu_out = nn.ReLU(); self.width = cout or c // 2

    def forward(self, x):
        held = x
        for conv, relu in zip(self.convs, self.relus): held = torch.cat([held, relu(conv(held))], dim=1)
        return self.relu_out(self.out(held))


class Dense(nn.Module):
    def __init__(self, cin, classes, stem, blocks):
        super().__init__(); self.stem = nn.Conv2d(cin, stem, 3, stride=2, padding=1); self.stem_relu = nn.ReLU(); b, c = [], stem
        for growth, layers, cout in blocks: b.append(DenseBlock(c, growth, layers, cout)); c = b[-1].width
        self.blocks = nn.Sequential(*b); self.pool = nn.AdaptiveAvgPool2d(1); self.flatten = nn.Flatten(); self.classifier = nn.Linear(c, classes)

    def forward(self, x): return self.classifier(self.flatten(self.pool(self.blocks(self.stem_relu(self.stem(x))))))


MNIST = dict(cin=1, classes=10, stem=8, blocks=((8, 3, 24), (16, 3, None)))
CIFAR = dict(cin=3, classes=100, stem=24, blocks=((32, 3, 96), (64, 3, 192), (96, 3, None)))


def _builder(name, spec):
    @ModelRegistry.register(name, label=f"{name} (package silent)", category="torch")
    class B:
        def __init__(self, device, input_shape, num_classes, pipeline_config): pass
        def build(self, configuration): return Dense(**spec)
        @classmethod
        def get_config_schema(cls): return []
        @classmethod
        def validate_config(cls, config, platform_cfg, input_shape): return True
    B.__name__ = B.__qualname__ = f"Builder_{name}"; globals()[B.__name__] = B


_builder("silent_dense_mnist", MNIST); _builder("silent_dense_cifar", CIFAR)
