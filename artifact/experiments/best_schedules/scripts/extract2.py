""
from klib import *; import pickle, hashlib, widths
from mimarsinan.mapping.support.pipelined_multiplexing import census_producers
from mimarsinan.mapping.support.position_multiplexing import copy_keys
D = Path(os.environ["PBEST"]) / "out/struct"; D.mkdir(parents=True, exist_ok=True); arch = sys.argv[1]; depth, w = arch.split("-"); W = load_w48(); tc = W.Toolchain(TREE); net = tc.network(depth, widths.width_of(w)); m = json.loads((D / f"{arch}.json").read_text()) if (D / f"{arch}.json").exists() else {}
for N in map(int, sys.argv[2].split(",")):
    if str(N) in m: continue

    base = tc.platform(ROW, cores=[{"count": N, "has_bias": True, "max_axons": 256, "max_neurons": 64}], declare={"carry_input_slots": 16, "split_wide_layers": True}); cen = tc.LD.shape_census(net, base); specs = list(cen.softcores)
    h = hashlib.sha256(repr([(s.input_count, s.output_count, s.operand_axons, s.perceptron_index, s.latency_tag, s.coalescing_group_id) for s in specs]).encode()).hexdigest()[:10]; m[str(N)] = h; f = D / f"{arch}_{h}.pkl"
    if not f.exists(): lo = cen.lane_ops; pickle.dump(dict(arch=arch, specs=specs, prod=census_producers(cen.wire_census, len(specs)), keys=copy_keys(specs, None), runs=list(cen.runs) if cen.runs is not None else [0] * len(specs), macs=net.host_census.get("onchip_macs"), lane_ops=float(sum(lo.values()) if isinstance(lo, dict) else lo)), open(f, "wb"))
    print(arch, N, h, len(specs), flush=True)
(D / f"{arch}.json").write_text(json.dumps(m))
