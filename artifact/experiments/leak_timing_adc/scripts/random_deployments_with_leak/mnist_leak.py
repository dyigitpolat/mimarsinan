""
import json, sys, time
from dataclasses import replace
import numpy as np, torch, torch.nn.functional as F
sys.path[:0] = [__import__('os').environ['T'] + '/tests']
from integration.odin_rtl_harness import ODIN_LAW, compare_cycle_counts, export_of, hard_core, mapping_of, traces_for
from mimarsinan.chip_simulation.membrane_leak import STEP_LEAK
from mimarsinan.chip_simulation.odin_rtl.cosim import run_cosim
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.mapping.latency.chip import ChipLatency
from mimarsinan.models.spiking.cycle_policy import cycle_neuron_policy
from mimarsinan.spiking.spike_trains import uniform_spike_train

T, HIDDEN, STEP, IMAGES, HELD = 6, 48, int(sys.argv[1]), int(sys.argv[2]), 5000
torch.set_num_threads(4); torch.manual_seed(0)
raw = '/work/research/mimarsinan/datasets/MNIST/raw/train-'
x = torch.from_numpy(np.frombuffer(open(raw + 'images-idx3-ubyte', 'rb').read(), np.uint8, offset=16).reshape(-1, 1, 28, 28).copy()).float() / 255
y = torch.from_numpy(np.frombuffer(open(raw + 'labels-idx1-ubyte', 'rb').read(), np.uint8, offset=8).copy()).long()
x = F.avg_pool2d(F.pad(x, (2, 2, 2, 2)), 4).flatten(1).clamp(0, 1)
trains = uniform_spike_train((x * T).round() / T, T)
tr, te = slice(0, len(x) - HELD), slice(len(x) - HELD, None)

class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u): ctx.save_for_backward(u); return (u >= 0).to(u)
    @staticmethod
    def backward(ctx, g): u, = ctx.saved_tensors; return g / (1 + (4 * u).square())

def grid(w): q = w.clamp(-7, 7); return q + (q.round() - q).detach()
w1 = torch.nn.Parameter(torch.randn(HIDDEN, 65) * 1.6); w2 = torch.nn.Parameter(torch.randn(10, HIDDEN + 1) * 2.0)
TH = (40.0, 60.0)
def layer(s, w, th):
    u = torch.zeros(s.shape[1], w.shape[0]); out = []; pot = 0
    for t in range(s.shape[0]):
        u = (u + s[t] @ grid(w)[:, :-1].T + grid(w)[:, -1]).clamp(0, 255)
        k = Spike.apply((u - th) / th); pot = pot + u; out.append(k); u = (u * (1 - k) - STEP).clamp(min=0)
    return torch.stack(out), pot
opt = torch.optim.Adam([w1, w2], lr=0.05); t0 = time.time(); E = 6
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, total_steps=E * ((len(x) - HELD) // 256))
for epoch in range(E):
    for idx in torch.randperm(len(x) - HELD)[: ((len(x) - HELD) // 256) * 256].split(256):
        h, _ = layer(trains[:, idx], w1, TH[0]); o, pot = layer(h, w2, TH[1])
        loss = F.cross_entropy(o.sum(0) * 1.5 + pot / 200, y[idx]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
W1, W2 = (w.detach().clamp(-7, 7).round() for w in (w1, w2)); wall = time.time() - t0

def law(step): return replace(ODIN_LAW, membrane_leak=STEP_LEAK, membrane_leak_amount=step) if step else ODIN_LAW
def core(w, th, src): return hard_core(w.T.numpy().astype(np.float64), threshold=th, sources=src + [SpikeSource(-3, 0, is_always_on=True)])
mapping = mapping_of([core(W1, TH[0], [SpikeSource(-2, i, is_input=True) for i in range(64)]),
                      core(W2, TH[1], [SpikeSource(0, i) for i in range(HIDDEN)])], [SpikeSource(1, i) for i in range(10)])
latency = ChipLatency(mapping).calculate()

def golden_counts(step):
    pol = cycle_neuron_policy("lif", "", "Novena", soma_law=law(step)); s = trains[:, te].double()
    for w, th in ((W1, TH[0]), (W2, TH[1])):
        st = pol.make_state(s.shape[1], w.shape[0], torch.device('cpu'), torch.float64); out = []
        for t in range(T):
            ev = torch.cat([s[t], torch.ones(s.shape[1], 1, dtype=torch.float64)], 1)
            out.append(pol.step(st, w.double(), ev, torch.tensor(th, dtype=torch.float64), hw_bias=None, thresholding_mode='<='))
        s = torch.stack(out)
    return s.sum(0)
leaky, kept = golden_counts(STEP), golden_counts(0); labels = y[te]
export = export_of(mapping, soma_law=law(STEP))
images = [trains[:, te][:, i].long().tolist() for i in range(IMAGES)]
samples = traces_for(mapping, images, simulation_length=T, chip_latency=latency, soma_law=law(STEP)); t1 = time.time()
res = run_cosim(export, [list(s.per_cycle) for s in samples], latencies=samples[0].trace.latencies)
diffs = compare_cycle_counts(res, samples)
rtl = res.window_counts(latencies=samples[0].trace.latencies, simulation_length=T, neurons=[HIDDEN, 10])
print(json.dumps(dict(network=f"64-{HIDDEN}-10", window=T, leak_step=STEP, thresholds=TH, train_s=round(wall, 1), held_out_digits=HELD,
    accuracy_golden_with_leak=round(float((leaky.argmax(1) == labels).float().mean()), 4),
    accuracy_golden_same_weights_no_leak=round(float((kept.argmax(1) == labels).float().mean()), 4),
    digits_whose_output_counts_the_leak_moves=int((leaky != kept).any(1).sum()),
    rtl_engine=res.build.engine, rtl_images=IMAGES, rtl_cycle_counts_compared=sum(len(s.trace.outputs) for s in samples) * (HIDDEN + 10),
    rtl_rows_that_differ=len(diffs), rtl_output_equals_golden=all(tuple(int(v) for v in leaky[i]) == rtl[i][1] for i in range(IMAGES)),
    rtl_output_spikes=len(res.capture.events), rtl_core_cycles=res.capture.cycles, rtl_wall_s=round(time.time() - t1, 1))))
