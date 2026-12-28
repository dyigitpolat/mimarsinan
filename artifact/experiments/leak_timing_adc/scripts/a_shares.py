""
from lib import *
import torch.nn as nn
out = {}
import screen_models
net = screen_models.CifarResNet18(1.0).eval(); layers = []
def hook(name):
    def f(m, i, o): layers.append((name, m.weight.numel(), m.weight.numel() * (o.shape[-1] * o.shape[-2] if o.dim() == 4 else 1)))
    return f
for n, m in net.named_modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)): m.register_forward_hook(hook(n))
net(torch.zeros(1, 3, 32, 32))
for key, rows in (("C1.T-LIF.a.B0.256x256", "routeb/rows_r20"), ("C1.T-LIF.at.B0.256x256", "tlif_tuned/rows_r20")):
    src = run_folder(Path("/scratch/tcad/cut/tread_lock/programs") / key); m = harvest.load_mapping({"working_directory": str(src)}); ir = entry(src, "Soft Core Mapping.ir_graph")
    banks = {b: v.core_matrix.shape for b, v in ir.weight_banks.items()}; cells = placed = 0; names = set()
    for s in m.stages:
        if s.kind != "neural": continue
        names.add(s.name)
        for c, ps in zip(s.hard_core_mapping.cores, s.hard_core_mapping.soft_core_placements_per_hard_core):
            for p in ps: placed += int(p["axons"]) * int(p["neurons"])
    host = [s.compute_op.name for s in m.stages if s.kind == "compute"]
    on = [(n, w, a) for n, w, a in layers if n.endswith("conv1")]; W, A = sum(w for _, w, _ in layers), sum(a for *_, a in layers)
    out[key] = dict(segments=len(names), host_operations=len(host), host_layers=[h.split()[0] for h in host], weight_banks_on_cores=[list(map(int, v)) for v in banks.values()], weights_on_cores_program=int(sum(int(np.prod(v)) for v in banks.values())), macs_on_cores_program=placed,
        layers_on_cores=[n for n, *_ in on], weight_layers=len(layers), weights=W, weights_on_cores=sum(w for _, w, _ in on), macs=A, macs_on_cores=sum(a for *_, a in on), weight_share_on_cores=round(sum(w for _, w, _ in on) / W, 4), mac_share_on_cores=round(sum(a for *_, a in on) / A, 4), T=int(json.loads((RA / rows / key / "config.json").read_text())["platform_constraints"]["simulation_steps"]))
d = json.loads((RA.parent / "imagenet/records/63d7c3274503/vit_b_16.neurram.W.structure.json").read_text())["host_census"]
D_, H, L, N = 768, 3072, 12, 197; mine = dict(patch=(3 * 16 * 16 * D_, 3 * 16 * 16 * D_ * 196), mlp=(2 * D_ * H * L, 2 * D_ * H * L * N), head=(D_ * 1000, D_ * 1000), attention_projections=(4 * D_ * D_ * L, 4 * D_ * D_ * L * N), attention_products=(0, 2 * N * N * D_ * L))
out["ViT-B/16"] = dict(record=d, weight_share_on_cores=round(d["onchip_params"] / (d["onchip_params"] + d["host_params"]), 4), mac_share_on_cores=round(d["onchip_macs"] / d["total_macs"], 4), by_shapes={k: dict(weights=w, macs=a) for k, (w, a) in mine.items()},
    by_shapes_share_on_cores=dict(weights=round(sum(mine[k][0] for k in ("patch", "mlp", "head")) / sum(v[0] for v in mine.values()), 4), macs=round(sum(mine[k][1] for k in ("patch", "mlp", "head")) / sum(v[1] for v in mine.values()), 4), macs_without_attention_products=round(sum(mine[k][1] for k in ("patch", "mlp", "head")) / (sum(v[1] for v in mine.values()) - mine["attention_products"][1]), 4)))
write_json(D / "out/A_shares.json", out); print(json.dumps(out, indent=1))
