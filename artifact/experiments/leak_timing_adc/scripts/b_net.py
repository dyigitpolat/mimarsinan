""
import torch, torch.nn.functional as F


def topology(widths):
    ""
    out, prev, cin = [], -1, widths[0]
    for s, cout in enumerate(widths):
        for b in range(2):
            i, st = s * 2 + b, 2 if (s > 0 and b == 0) else 1; c1 = len(out); out.append((f"stages_{i}_conv1", [prev], 3, st, 1, cin, cout)); sc = prev
            if st == 2: sc = len(out); out.append((f"stages_{i}_pick", [prev], 1, 2, 0, cin, cin))
            out.append((f"stages_{i}_conv2", [c1, sc], 3, 1, 1, cout + cin, cout)); prev, cin = len(out) - 1, cout
    return out


class Fire(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, theta): ctx.save_for_backward(u / theta); return (u >= theta).to(u.dtype)
    @staticmethod
    def backward(ctx, g):
        r, = ctx.saved_tensors; return g * F.relu(1 - (r - 1).abs()), None


def uniform(count, T):
    ""
    n = count.double(); t = torch.arange(T, device=count.device, dtype=torch.float64).view(-1, *[1] * n.dim()); sp = T / n.clamp(min=1)
    s = (n != 0) & (n != T) & (torch.floor(t / sp) < n) & (torch.floor(t % sp) == 0); return (s | (n == T)).float()


def layer(train, W, b, theta, stride, pad, k, grad_scale=None):
    ""
    T, B = train.shape[:2]; q = F.conv2d(train.flatten(0, 1), W, b, stride=stride, padding=pad); q = q.view(T, B, *q.shape[1:]); u = torch.zeros_like(q[0]); out = []
    for t in range(T):
        u = u + q[t]; s = Fire.apply(u, theta); u = u - theta * s
        if k is not None: u = u - (torch.floor(u * 2.0 ** -k) - u * 2.0 ** -k).detach() - u * 2.0 ** -k
        out.append(s)
    return torch.stack(out)


def run(entry, topo, W, b, theta, k, keep=False):
    ""
    trains, last = {-1: entry}, {}
    for i, (_n, src, *_r) in enumerate(topo):
        for s in src: last[s] = i
    counts = []
    for i, (_n, src, ks, st, pad, _ci, _co) in enumerate(topo):
        trains[i] = layer(torch.cat([trains[s] for s in src], 2) if len(src) > 1 else trains[src[0]], W[i], b[i], theta[i], st, pad, k)
        if keep: counts.append(trains[i].sum(0))
        for s in list(trains):
            if last.get(s, len(topo)) <= i: del trains[s]
    return counts if keep else trains[len(topo) - 1].sum(0)
