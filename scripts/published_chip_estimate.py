#!/usr/bin/env python
"""The toolchain's estimate of published networks on fabricated in-memory chips, against the published measurements.

Each file of ``scripts/published_chips`` describes one chip from its paper (geometry, plan keys and every physics
constant with its source) and was committed before any estimate ran. This script reads a description, converts the
paper's network, lays it out, plans it and prices it through the scaling ladder's functions, the path of every
estimated design point, and prints time and energy per image as estimate over measurement. Nothing is built and no
constant is fitted.

    python scripts/published_chip_estimate.py --chip jia2021_16nm --network resnet50 [--slots 16] --out OUT.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from mimarsinan.deployment_record.introspection import scaling_ladder as LD  # noqa: E402
from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING  # noqa: E402
from mimarsinan.mapping.verification.onchip_fraction import estimate_onchip_fractions  # noqa: E402
from mimarsinan.pipelining.core.platform_constraints_resolver import build_platform_constraints_resolved  # noqa: E402
from mimarsinan.torch_mapping.converter import convert_torch_model  # noqa: E402

import scaling_ladder as ladder  # noqa: E402

CHIPS = Path(__file__).with_name("published_chips")
#: The rows of one array: a fan-in above them on a one-array chip runs as several layers whose results are added.
ONE_ARRAY_ROWS = 2304


def _conv(cin: int, cout: int, kernel: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=True), nn.ReLU())


class SplitDense(nn.Module):
    """A dense layer whose fan-in is cut at the array's rows: the parts' digital results are added."""

    def __init__(self, inputs: int, outputs: int, rows: int) -> None:
        super().__init__()
        self.cuts = tuple(range(0, inputs, rows)) + (inputs,)
        self.parts = nn.ModuleList(nn.Linear(b - a, outputs) for a, b in zip(self.cuts, self.cuts[1:]))
        self.relu = nn.ReLU()

    def forward(self, x):
        total = self.parts[0](x[:, self.cuts[0]:self.cuts[1]])
        for part, a, b in zip(list(self.parts)[1:], self.cuts[1:], self.cuts[2:]):
            total = total + part(x[:, a:b])
        return self.relu(total)


def vgg11() -> Tuple[nn.Module, Tuple[int, ...], int]:
    return nn.Sequential(
        _conv(3, 128), _conv(128, 128), _conv(128, 128), _conv(128, 128), nn.AvgPool2d(2),
        _conv(128, 256), _conv(256, 256), nn.AvgPool2d(2), _conv(256, 256), _conv(256, 256), nn.AvgPool2d(2),
        nn.Flatten(), nn.Linear(4096, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024),
    ), (3, 32, 32), 1024


def cifar_cnn() -> Tuple[nn.Module, Tuple[int, ...], int]:
    return nn.Sequential(
        _conv(3, 128), _conv(128, 128), nn.AvgPool2d(2), _conv(128, 256), _conv(256, 256), nn.AvgPool2d(2),
        _conv(256, 256), _conv(256, 256), nn.AvgPool2d(2), nn.Flatten(), SplitDense(4096, 1024, ONE_ARRAY_ROWS),
        nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10),
    ), (3, 32, 32), 10


class _Bottleneck(nn.Module):
    """ResNet-50's block with the stride on its first 1 x 1 convolution. The projection is a convolution of two groups,
    which the toolchain runs outside the arrays, as the chip's demonstration does."""

    def __init__(self, cin: int, width: int, stride: int) -> None:
        super().__init__()
        cout = 4 * width
        self.body = nn.Sequential(_conv(cin, width, 1, stride), _conv(width, width), nn.Conv2d(width, cout, 1))
        self.shortcut = nn.Conv2d(cin, cout, 1, stride, groups=2) if stride != 1 or cin != cout else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.body(x) + self.shortcut(x))


def resnet50() -> Tuple[nn.Module, Tuple[int, ...], int]:
    blocks, cin = [], 64
    for stack, (width, count) in enumerate(((64, 3), (128, 4), (256, 6), (512, 3))):
        for k in range(count):
            blocks.append(_Bottleneck(cin, width, 2 if stack and not k else 1))
            cin = 4 * width
    return nn.Sequential(*blocks, nn.AvgPool2d(7), nn.Flatten(), nn.Linear(2048, 1000)), (64, 56, 56), 1000


NETWORKS = {"vgg11": vgg11, "resnet50": resnet50, "cnn_4b": cifar_cnn, "cnn_1b": cifar_cnn}


def described_platform(chip: Dict[str, Any], network: str, slots: int, value_bits: int = 0) -> Dict[str, Any]:
    """The resolved platform of a description: its geometry, its plan and its constants as declared physics.
    ``value_bits`` replaces a value width the toolchain does not take (one bit): only the bytes of values follow it."""
    variant = chip["variants"][network] if "variants" in chip else chip
    batch = {"batch_pipeline_slots": slots, "carry_input_slots": slots} if slots else {}
    width = {"activation_bits": value_bits} if value_bits else {}
    return build_platform_constraints_resolved({**variant["platform"], **chip["plan"]["keys"], **batch, **width,
                                                "platform_physics_overrides": variant["physics"]})


def ladder_network(name: str) -> LD.LadderNetwork:
    torch.manual_seed(0)
    model, shape, classes = NETWORKS[name]()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        flow = convert_torch_model(model.eval(), shape, classes, packaging=MVM_PACKAGING, strict=False).eval()
        params, macs, ops = estimate_onchip_fractions(flow, shape, classes, metrics=("params", "macs", "ops"))
    return LD.LadderNetwork(
        name=name, mapper_repr=flow.get_mapper_repr(), resolution=shape,
        total_params=float(sum(p.numel() for p in flow.parameters())),
        host_census={"host_macs": macs.host, "onchip_macs": macs.onchip, "compute_op_count": ops.host,
                     "host_params": params.host, "onchip_params": params.onchip},
        conversion=LD.certificate_record(getattr(flow, "conversion_certificate", None)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chip", required=True)
    parser.add_argument("--network", required=True, choices=sorted(NETWORKS))
    parser.add_argument("--slots", type=int, default=0)
    parser.add_argument("--value-bits", type=int, default=0, help="a departure from the described value width")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start, path = time.time(), CHIPS / f"{args.chip}.json"
    chip = json.loads(path.read_text())
    measured = chip["networks"][args.network]["measured"]
    seconds = 1.0 / measured["images_per_s"]
    joules = measured["uj_per_image"] * 1e-6 if "uj_per_image" in measured else 1.0 / measured["images_per_s_per_w"]
    platform = described_platform(chip, args.network, args.slots, args.value_bits)
    network = ladder_network(args.network)
    census = LD.shape_census(network, platform)
    scheduled = LD.schedule_program(network, census, platform, ladder.program_facts,
                                    tiles=LD.packed_tiles(census, platform))
    out: Dict[str, Any] = {
        "chip": args.chip, "description_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "readings_written": chip["readings_written"], "estimated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "network": args.network, "slots": args.slots, "value_bits_departure": args.value_bits or None, "host_census": network.host_census,
        "measured": {"s_per_image": seconds, "uj_per_image": joules * 1e6}, "refusal": scheduled.refusal}
    if scheduled.refusal is None:
        priced = LD.price_scheduled(network, census, scheduled, {**platform, "inference_batch_K": max(args.slots, 1)})
        terms = {part: {k: [band.low, band.nominal, band.high] for k, band in columns.items()}
                 for part, columns in priced.terms.items()}
        out.update(passes=priced.passes, written_passes=priced.written_passes, latency_steps=priced.latency_steps,
                   period_bytes=priced.period_bytes, packed_tiles=priced.packed_tiles, terms=terms,
                   refusals=priced.refusals, write_law={k: str(v) for k, v in priced.write_law.items()})
    out["wall_s"] = round(time.time() - start, 1)
    args.out.write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: out.get(k) for k in ("chip", "network", "slots", "refusal", "passes", "written_passes",
                                              "period_bytes", "wall_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
