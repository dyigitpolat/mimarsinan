""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "n5")); import lib as LIB; import numpy as np, torch, tuned_program as TP
from mimarsinan.mapping.platform.cell_error import declared_cell_error
if sys.argv[6:] == ["unrounded"]: TP.array_executor.round_half_away = lambda v: v
torch.cuda.set_per_process_memory_fraction(0.30); net = torch.load(sys.argv[1], weights_only=False); DRIVE = sys.argv[5]; D = int(sys.argv[3]); cell = dict(neurram=dict(description="neurram", curve="one_day"), hermes_64=dict(description="hermes_64", curve="measured"))[sys.argv[2]]
TP.load_plan = LIB.load_plan
x = torch.load("records/revision/noise/probe/flat/dev.pt")["x"].cuda(); m = TP.load_plan("B5L")
e = TP.executor(m, net, device="cuda:0", error=declared_cell_error(dict(cell_error=cell)), exact_layers=frozenset({("bank", 20)}), input_drive=DRIVE); p = e.programs[0]; er = e._runs[0].errors; out = []
for k in range(1, D + 1):
    o = e.run(x, deployment=k).cpu(); E = [torch.zeros(p.layer_shape[("layer", i)], dtype=torch.float64) for i in range(21)]
    for i, t in enumerate(p.tiles):
        if t.layer[0] == "layer": E[t.layer[1]][np.ix_(t.rows, t.columns)] = er.of_tile(i, torch.as_tensor(p.blocks[t.block], device="cuda:0"), deployment=k, batch=0).cpu()
    out.append(dict(outputs=o, errors=E))
torch.save(dict(net=sys.argv[1], curve=sys.argv[2], draws=out), sys.argv[4]); print("exported", len(out), "draws")
