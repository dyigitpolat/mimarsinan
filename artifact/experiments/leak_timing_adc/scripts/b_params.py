""
from lib import *
import b_net


def params(ir, topo):
    ""
    by = {}
    for c in ir.get_neural_cores():
        if getattr(c, "_depth_relay", False): continue
        by.setdefault(int(c.perceptron_index), {}).setdefault(tuple(c.perceptron_output_slice), []).append(c)
    out = []
    assert len(by) == len(topo), (len(by), len(topo))
    for (name, _s, k, _st, _p, cin, cout), pi in zip(topo, sorted(by)):
        W, b, th = torch.zeros(cout, cin, k, k), torch.zeros(cout), set()
        for (lo, hi), cores in by[pi].items():
            m = ir.weight_banks[cores[0].weight_bank_id].core_matrix; assert name in cores[0].name, (name, cores[0].name); assert m.shape == (cin * k * k, hi - lo), (name, m.shape)
            assert all(c.weight_bank_id == cores[0].weight_bank_id and np.array_equal(c.hardware_bias, cores[0].hardware_bias) and np.ndim(c.threshold) == 0 for c in cores)
            W[lo:hi] = torch.from_numpy(np.asarray(m, dtype=np.float64).T.reshape(hi - lo, cin, k, k)).float(); b[lo:hi] = torch.from_numpy(np.asarray(cores[0].hardware_bias, dtype=np.float64)).float(); th |= {float(c.threshold) for c in cores}
        assert len(th) == 1 and torch.equal(W, W.round()) and torch.equal(b, b.round()), (name, th); out.append((W, b, th.pop()))
    return out


def patch(ir, topo, new):
    ""
    by = {}
    for c in ir.get_neural_cores():
        if not getattr(c, "_depth_relay", False): by.setdefault(int(c.perceptron_index), []).append(c)
    for (name, *_r), pi, (W, b, th) in zip(topo, sorted(by), new):
        for c in by[pi]:
            lo, hi = c.perceptron_output_slice; bank = ir.weight_banks[c.weight_bank_id]; m = W[lo:hi].reshape(hi - lo, -1).T.double().numpy()
            if not np.array_equal(bank.core_matrix, m): bank.core_matrix = m.astype(bank.core_matrix.dtype)
            c.hardware_bias = b[lo:hi].double().numpy().astype(np.asarray(c.hardware_bias).dtype); c.threshold = type(c.threshold)(th)
    return ir
