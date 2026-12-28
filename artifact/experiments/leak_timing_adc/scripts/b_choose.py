""
from lib import *
import b_net, b_params
name, T, k, f, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
cfg = json.loads((D / "b_runs" / name / "map/config.json").read_text()); w = cfg["deployment_parameters"]["model_config"]["width"]; topo = b_net.topology(tuple(max(8, int(c * w / 8 + .5) * 8) for c in (64, 128, 256, 512)))
P = b_params.params(entry(run_folder(D / "b_runs" / name / "map"), "Soft Core Mapping.ir_graph"), topo); new = [(p[0], p[1], max(1.0, float(round(p[2] * f)))) for p in P]
torch.save(dict(params=new, T=T, k=k, factor=f, topo=topo, name=name), out); print("weights on cores", sum(p[0].numel() for p in P), "non-zero", sum(int((p[0] != 0).sum()) for p in P), "cores of 256 x 64 by cells", sum(p[0].numel() for p in P) / 16384, "thresholds", [p[2] for p in new], "macs", sum(p[0].numel() for p in P))
