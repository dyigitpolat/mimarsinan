""
from lib import *
run = run_folder(D / "b_runs" / sys.argv[1]); ir = entry(run, "Soft Core Mapping.ir_graph"); import collections
by = collections.OrderedDict()
for c in ir.get_neural_cores():
    r = bool(getattr(c, "_depth_relay", False)); k = (c.perceptron_index, r, c.weight_bank_id); by.setdefault(k, []).append(c)
print("weight banks", {b: v.core_matrix.shape for b, v in ir.weight_banks.items()})
for k, v in by.items():
    c = v[0]; print(k, len(v), c.name[:40], "theta", c.threshold, "lat", c.latency, "slice", getattr(c, "perceptron_output_slice", None), "col", getattr(c, "perceptron_output_column", None), "in", np.asarray(c.input_sources).shape, "bias", None if c.hardware_bias is None else (np.asarray(c.hardware_bias).min(), np.asarray(c.hardware_bias).max()), "scale", float(np.asarray(torch.as_tensor(c.activation_scale)).reshape(-1)[0]))
for o in ir.get_compute_ops(): print("host", o.id, o.name, o.op_type)
print({k: getattr(ir.get_neural_cores()[0], k) for k in vars(ir.get_neural_cores()[0]) if k not in ("input_sources", "core_matrix")})
